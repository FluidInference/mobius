"""PyTorch reference for TinyASR hi-mr-ur: upstream modules, strict weight load, greedy TDT."""
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

ROOT = Path(__file__).parent
CKPT = ROOT / "upstream/checkpoints/float32/hi-mr-ur"

# Upstream imports k2 and icefall for training only. Only the two forward activations matter here.
_k2 = types.ModuleType("k2")
_k2.swoosh_l_forward = _k2.swoosh_l = lambda x: nn.functional.softplus(x - 4.0) - 0.08 * x - 0.035
_k2.swoosh_r_forward = _k2.swoosh_r = lambda x: nn.functional.softplus(x - 1.0) - 0.08 * x - 0.313261687
_k2.swoosh_l_forward_and_deriv = _k2.swoosh_r_forward_and_deriv = None
_utils = types.ModuleType("icefall.utils")
_utils.torch_autocast = lambda *a, **k: nullcontext()
sys.modules.update({"k2": _k2, "icefall": types.ModuleType("icefall"), "icefall.utils": _utils})
sys.path.insert(0, str(ROOT / "upstream/train/zipformer_v9a"))

from subsampling import Conv2dSubsampling  # noqa: E402
from zipformer import Zipformer2  # noqa: E402

CONFIG = json.loads((CKPT / "config.json").read_text())
RC, TEXT = CONFIG["runtime_config"], CONFIG["text_config"]
LANGS = [TEXT[f"lang.{i}"] for i in range(RC["n_langs"])]


def _stack(name):
    return tuple(RC[f"{name}.{i}"] for i in range(RC["n_stacks"]))


class ReferenceEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims = _stack("encoder_dim")
        self.encoder_embed = Conv2dSubsampling(80, dims[0])
        self.encoder = Zipformer2(
            downsampling_factor=_stack("downsampling_factor"), encoder_dim=dims,
            num_encoder_layers=_stack("num_encoder_layers"), encoder_unmasked_dim=dims,
            query_head_dim=_stack("query_head_dim"), pos_head_dim=_stack("pos_head_dim"),
            value_head_dim=_stack("value_head_dim"), num_heads=_stack("num_heads"),
            feedforward_dim=_stack("feedforward_dim"), cnn_module_kernel=_stack("cnn_module_kernel"),
            pos_dim=RC["pos_dim"], causal=True, chunk_size=(-1,), left_context_frames=(-1,))
        self.lang_embed = nn.Embedding(16, dims[0])

    def forward(self, feats, lang, valid=None):
        """feats (1, T, 80). `valid`: real fbank frames when feats are padded to a fixed window."""
        x, lens = self.encoder_embed(feats, torch.tensor([feats.shape[1]]))
        x = (x + self.lang_embed(torch.tensor([lang]))[:, None]).permute(1, 0, 2)
        mask = None
        if valid is not None:
            mask = (torch.arange(x.shape[0]) >= (valid - 7) // 2)[None]
        return self.encoder(x, lens, mask)[0][:, 0]  # (T', 512)


def load_state():
    return load_file(str(CKPT / "model.dequantized.safetensors"))


def load_reference():
    sd, model = load_state(), ReferenceEncoder().eval()
    own = model.state_dict()
    sub = {k: v for k, v in sd.items() if k.startswith(("encoder.", "encoder_embed.", "lang_embed."))}
    missing, extra = sorted(set(own) - set(sub)), sorted(set(sub) - set(own))
    assert not missing and not extra, (missing[:8], extra[:8])
    model.load_state_dict(sub, strict=True)
    return model, sd


def fbank(samples):
    o = knf.FbankOptions()
    o.frame_opts.dither, o.frame_opts.snip_edges, o.frame_opts.samp_freq = 0.0, False, 16000
    o.mel_opts.num_bins, o.mel_opts.high_freq = 80, -400
    f = knf.OnlineFbank(o)
    f.accept_waveform(16000, samples.tolist())
    f.input_finished()
    return np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]).astype(np.float32)


class GreedyTdt:
    """Port of Model::greedy_tdt in the Rust runtime, including per-language token masks."""

    def __init__(self, sd):
        self.sd = sd
        self.tokens = json.loads((CKPT / "tokens.json").read_text())
        self.lstm = nn.LSTM(512, 512, batch_first=True)
        self.lstm.load_state_dict({k[13:]: v for k, v in sd.items() if k.startswith("decoder.lstm.")})
        vocab = sd["joiner.output_linear.weight"].shape[0]
        own = [set(TEXT.get(f"lang.{i}.own", "")) for i in range(len(LANGS))]
        self.allowed = []
        for k in range(len(LANGS)):
            theirs = set().union(*own) - own[k]
            self.allowed.append(torch.tensor([not (set(self.tokens[i]) & theirs) for i in range(vocab)]))

    @torch.no_grad()
    def __call__(self, enc, lang):
        sd, L = self.sd, nn.functional.linear
        ep = L(enc, sd["joiner.encoder_proj.weight"], sd["joiner.encoder_proj.bias"])
        emb, ctx, state = sd["decoder.embedding.weight"], [torch.zeros(512), sd["decoder.embedding.weight"][0]], None

        def predict(state_h):
            y = torch.relu(nn.functional.conv1d(torch.stack(ctx[-2:], 1)[None], sd["decoder.conv.weight"], groups=128))[0, :, 0]
            y = y + sd["decoder.lstm_gate_m.g"] * L(state_h, sd["decoder.lstm_proj.weight"]) + sd["lang_dec.weight"][lang]
            return L(y, sd["joiner.decoder_proj.weight"], sd["joiner.decoder_proj.bias"])

        # the start token is consumed by the LSTM before the first prediction (see Decoding::new)
        h, state = self.lstm(emb[0][None, None])
        dec, out, i, run = predict(h[0, 0]), [], 0, 0
        while i < len(ep):
            j = torch.tanh(ep[i] + dec)
            logits = L(j, sd["joiner.output_linear.weight"], sd["joiner.output_linear.bias"])
            dur = L(j, sd["joiner.duration_linear.weight"], sd["joiner.duration_linear.bias"])
            tok = int(logits.masked_fill(~self.allowed[lang], -1e9).argmax())
            if tok == 0:
                d, run = 1 + int(dur[1:].argmax()), 0
            else:
                d = int(dur.argmax())
                out.append(tok)
                ctx.append(emb[tok])
                h, state = self.lstm(emb[tok][None, None], state)
                dec = predict(h[0, 0])
                run = run + 1 if d == 0 else 0
                if run >= 5:
                    d, run = 1, 0
            i += d
        return out

    def text(self, ids):
        return "".join(self.tokens[i] for i in ids).replace("▁", " ").strip()
