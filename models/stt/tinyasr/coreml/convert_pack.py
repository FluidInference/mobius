"""PACK=... convert_pack.py encoder|search: any TinyASR pack -> build/PACK/*.mlpackage, pack.json, vocab.json.

encoder_fp16 (Neural Engine, iOS 17), encoder_int4 (GPU, iOS 18): features (1, 1, 1511, 80), mask (1, 1, 1, 752), language (1,)
decoder: tokens (4, context), -1 for none, language (1,) [, h, c (4, H)] -> projected [, h_out, c_out] [, hidden]
joint:   encoder (1, 512), decoder (4, 512), language (1,) -> token_logprobs (4, V) [, duration_logprobs (4, D)]
eou:     encoder (1, 50, 512), right-aligned, mask (1, 50), hidden (1, 512) -> probability (1,)
"""
import json, sys
import coremltools as ct, numpy as np, torch
import torch.nn.functional as F
from coremltools.models.utils import _apply_graph_pass
from safetensors.torch import load_file
from torch import nn
import packs
from packs import BUILD, CONTEXT, IS_ZAP, LANGS, RC, TEXT, TOKENS, TZF
from tzf_codes import PackInt8, quantized
sys.path.insert(0, str(packs.ROOT / "upstream/train"))
import model_io
f32, i32 = np.float32, np.int32

def state():
    _, s = model_io.read_tzf(str(TZF))
    return {k: torch.from_numpy(np.array(v, dtype=np.float32)) for k, v in s.items()}

def linear(w, b=None):
    m = nn.Linear(w.shape[1], w.shape[0], bias=b is not None); m.weight.data = w.clone()
    if b is not None: m.bias.data = b.clone()
    return m

def named(sd, k): return linear(sd[k + ".weight"], sd.get(k + ".bias"))

class Decoder(nn.Module):
    def __init__(self, sd, vocab, hidden):
        super().__init__()
        d, self.has_lstm, self.has_conv2, self.hidden = "decoder.", "decoder.lstm.weight_ih_l0" in sd, "decoder.conv2_dw.weight" in sd, hidden
        self.emb = nn.Embedding.from_pretrained(sd[d + "embedding.weight"][:vocab].clone())
        w = sd[d + "conv.weight"]; self.conv = nn.Conv1d(w.shape[0], w.shape[0], w.shape[-1], groups=w.shape[0] // w.shape[1], bias=False); self.conv.weight.data = w.clone()
        if self.has_conv2:
            w = sd[d + "conv2_dw.weight"].reshape(512, 1, -1)
            self.dw = nn.Conv1d(512, 512, w.shape[-1], groups=512); self.dw.weight.data, self.dw.bias.data = w.clone(), sd[d + "conv2_dw.bias"].clone()
            self.cin, self.cout, self.cgate = named(sd, d + "conv2_in"), named(sd, d + "conv2_out"), float(sd[d + "conv2_gate.g"])
        if self.has_lstm:
            self.ih = linear(sd[d + "lstm.weight_ih_l0"], sd[d + "lstm.bias_ih_l0"] + sd[d + "lstm.bias_hh_l0"])
            self.hh, self.proj, self.gate = linear(sd[d + "lstm.weight_hh_l0"]), linear(sd[d + "lstm_proj.weight"]), float(sd[d + "lstm_gate_m.g"])
        self.out = named(sd, "joiner.decoder_proj")
        self.register_buffer("lang", sd["lang_dec.weight"][:len(LANGS)].clone() if "lang_dec.weight" in sd else torch.zeros(len(LANGS), 512))

    def forward(self, tokens, language, h=None, c=None):
        e = self.emb(tokens.clamp(min=0).long()) * (tokens >= 0).float()[..., None]
        x = torch.relu(self.conv(e.transpose(1, 2))); y = x[..., -1]
        if self.has_conv2:
            a, g = self.cin(self.dw(x)[..., 0]).chunk(2, -1)
            y = y + self.cgate * self.cout(a * F.silu(g))
        if self.has_lstm:
            i, f, g, o = (self.ih(e[:, -1]) + self.hh(h)).chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c)
            y = y + self.gate * self.proj(h)
        y = y + self.lang[language.long()]
        return (self.out(y),) + ((h, c) if self.has_lstm else ()) + ((y,) if self.hidden else ())

class Joint(nn.Module):
    def __init__(self, sd, vocab):
        super().__init__()
        j = "joiner."; self.enc = named(sd, j + "encoder_proj")
        self.out = linear(sd[j + "output_linear.weight"][:vocab], sd[j + "output_linear.bias"][:vocab])
        self.dur = named(sd, j + "duration_linear") if j + "duration_linear.weight" in sd else None
        self.register_buffer("bias", torch.where(torch.tensor([packs.allowed(k, vocab) for k in range(len(LANGS))]), 0.0, -1e4))

    def forward(self, encoder, decoder, language):
        x = torch.tanh(self.enc(encoder) + decoder)
        t = torch.log_softmax(self.out(x) + self.bias[language.long()], -1)
        return (t, torch.log_softmax(self.dur(x), -1)) if self.dur is not None else t

class EndOfTurn(nn.Module):
    """model.rs Head: attention-pooled + last encoder frame + decoder output."""
    def __init__(self, h):
        super().__init__()
        self.e, self.att, self.d, self.o0, self.o2 = (named(h, k) for k in ("e.0", "att", "d.0", "out.0", "out.2"))
        self.register_buffer("pos", h["pos"].reshape(1, 50, -1).clone())

    def forward(self, encoder, mask, hidden):
        h = F.gelu(self.e(encoder)) + self.pos
        w = (self.att(h)[..., 0] + (mask - 1.0) * 1e4).softmax(-1)
        x = torch.cat([(w[..., None] * h).sum(1), h[:, -1], F.gelu(self.d(hidden))], -1)
        return torch.sigmoid(self.o2(F.gelu(self.o0(x))))[:, 0]

def save(m, name, inputs, outputs, int8=True):
    ex = tuple(torch.zeros(s, dtype=torch.int32 if t is i32 else torch.float32) for _, s, t in inputs)
    with torch.no_grad(): tr = torch.jit.trace(m.eval(), ex, check_trace=False)
    ml = ct.convert(tr, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17, compute_precision=ct.precision.FLOAT32,
        inputs=[ct.TensorType(n, s, t) for n, s, t in inputs], outputs=[ct.TensorType(n, dtype=f32) for n in outputs], skip_model_load=True)
    if int8:
        p = PackInt8(quantized(TZF.with_suffix(".tzf.gz"))); ml = _apply_graph_pass(ml, p, skip_model_load=True); print(name, "int8 tensors", p.done, "left", p.left)
    ml.save(str(BUILD / f"{name}.mlpackage")); print("saved", name, flush=True)

def search():
    sd = state(); vocab = min(len(TOKENS), sd["joiner.output_linear.weight"].shape[0])
    head = packs.CKPT / "eou_head.dequantized.safetensors"; head = load_file(str(head)) if head.exists() else None
    if head: head = {k.removeprefix("eou_head."): v.float() for k, v in head.items()}
    d = Decoder(sd, vocab, head is not None); inputs = [("tokens", (4, CONTEXT), i32), ("language", (1,), i32)]; outputs = ["projected"]
    if d.has_lstm: inputs += [(n, (4, d.hh.weight.shape[1]), f32) for n in "hc"]; outputs += ["h_out", "c_out"]
    if head: outputs.append("hidden")
    save(d, "decoder", inputs, outputs)
    j = Joint(sd, vocab)
    save(j, "joint", [("encoder", (1, 512), f32), ("decoder", (4, 512), f32), ("language", (1,), i32)], ["token_logprobs"] + (["duration_logprobs"] if j.dur is not None else []))
    if head: save(EndOfTurn(head), "end_of_turn", [("encoder", (1, 50, 512), f32), ("mask", (1, 50), f32), ("hidden", (1, 512), f32)], ["probability"], int8=False)
    langs = [{"code": c, "sentenceEnds": TEXT.get(f"lang.{k}.ends", ".?!…"), "fullStop": TEXT.get(f"lang.{k}.full_stop", "."), "units": TEXT.get(f"lang.{k}.units", "word")} for k, c in enumerate(LANGS)]
    (BUILD / "pack.json").write_text(json.dumps({"pack": packs.PACK, "languages": langs, "contextSize": CONTEXT, "stateSize": d.hh.weight.shape[1] if d.has_lstm else 0,
        "hasDurations": j.dur is not None, "hasEndOfTurn": head is not None}, ensure_ascii=False, indent=2) + "\n")
    (BUILD / "vocab.json").write_text(json.dumps(TOKENS[:vocab], ensure_ascii=False))

def encoder(only=""):
    from common import WINDOW
    sd = state()
    if IS_ZAP:
        from zap_encoder import ZapEncoder; m = ZapEncoder(sd, RC, WINDOW)
    else:
        from ane_encoder import AneEncoder
        from reference import reference_from; m = AneEncoder(reference_from(sd), WINDOW, "skew", len(LANGS))
    m.eval(); ex = (torch.randn(1, 1, WINDOW, 80), torch.ones(1, 1, 1, m.s), torch.zeros(1, dtype=torch.int32))
    with torch.no_grad(): t = torch.jit.trace(m, ex, check_trace=False)
    for target, name in (("iOS17", "encoder_fp16"), ("iOS18", "encoder_ios18")):
        if only and only not in ("fp16" if target == "iOS17" else "int4"): continue
        ml = ct.convert(t, convert_to="mlprogram", minimum_deployment_target=getattr(ct.target, target), compute_precision=ct.precision.FLOAT16,
            inputs=[ct.TensorType("features", ex[0].shape, f32), ct.TensorType("mask", ex[1].shape, f32), ct.TensorType("language", (1,), i32)],
            outputs=[ct.TensorType("encoder", dtype=f32)], skip_model_load=True)
        if target == "iOS18":
            from pack_int4 import pack; ml = pack(ml, TZF.with_suffix(".tzf.gz")); name = "encoder_int4"
        ml.save(str(BUILD / f"{name}.mlpackage")); print("saved", name, flush=True)

if __name__ == "__main__": {"encoder": encoder, "search": search}[sys.argv[1]](*sys.argv[2:])
