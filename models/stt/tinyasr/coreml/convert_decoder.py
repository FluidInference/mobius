"""Decoder and joint -> build/decoder.mlpackage, build/joint.mlpackage (iOS 17, CPU, fp32 compute, INT8 weights).

Batch 4 = beam width; greedy uses row 0. The weights are the shipped INT8 codes and scales, unchanged.
decoder: tokens int32 (4, 2) = previous two ids, -1 for "none"; language (1,); h, c (4, 512) -> projected, h_out, c_out
         Start: tokens [-1, 0], zero h and c. The LSTM consumes the newer token.
joint:   encoder (1, 512) one frame, decoder (4, 512), language (1,) -> token_logprobs (4, V), duration_logprobs (4, 5)
"""
import sys
import coremltools as ct, numpy as np, torch
from coremltools.models.utils import _apply_graph_pass
from torch import nn
from tzf_codes import PackInt8, quantized
from reference import LANGS, ROOT, GreedyTdt, load_state

PREC = sys.argv[1] if len(sys.argv) > 1 else "FLOAT32"
SUFFIX = "" if PREC == "FLOAT32" else "-fp16"

def linear(w, b=None):
    m = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
    m.weight.data = w.clone()
    if b is not None: m.bias.data = b.clone()
    return m

class Decoder(nn.Module):
    def __init__(self, sd):
        super().__init__()
        d = "decoder."
        self.emb = nn.Embedding.from_pretrained(sd[d + "embedding.weight"].clone())
        self.conv = nn.Conv1d(512, 512, 2, groups=128, bias=False); self.conv.weight.data = sd[d + "conv.weight"].clone()
        self.ih = linear(sd[d + "lstm.weight_ih_l0"], sd[d + "lstm.bias_ih_l0"] + sd[d + "lstm.bias_hh_l0"])
        self.hh = linear(sd[d + "lstm.weight_hh_l0"])
        self.proj, self.gate = linear(sd[d + "lstm_proj.weight"]), float(sd[d + "lstm_gate_m.g"])
        self.out = linear(sd["joiner.decoder_proj.weight"], sd["joiner.decoder_proj.bias"])
        self.register_buffer("lang", sd["lang_dec.weight"][:len(LANGS)].clone())

    def forward(self, tokens, language, h, c):
        e = self.emb(tokens.clamp(min=0).long()) * (tokens >= 0).float()[..., None]
        i, f, g, o = (self.ih(e[:, 1]) + self.hh(h)).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        y = torch.relu(self.conv(e.transpose(1, 2)))[..., 0] + self.gate * self.proj(h) + self.lang[language.long()]
        return self.out(y), h, c

class Joint(nn.Module):
    def __init__(self, sd, allowed):
        super().__init__()
        j = "joiner."
        self.enc = linear(sd[j + "encoder_proj.weight"], sd[j + "encoder_proj.bias"])
        self.out = linear(sd[j + "output_linear.weight"], sd[j + "output_linear.bias"])
        self.dur = linear(sd[j + "duration_linear.weight"], sd[j + "duration_linear.bias"])
        self.register_buffer("bias", torch.where(torch.stack(allowed), 0.0, -1e4))

    def forward(self, encoder, decoder, language):
        x = torch.tanh(self.enc(encoder) + decoder)
        return torch.log_softmax(self.out(x) + self.bias[language.long()], -1), torch.log_softmax(self.dur(x), -1)

def convert(m, name, inputs, outputs):
    ex = tuple(torch.zeros(s, dtype=torch.int32 if t is np.int32 else torch.float32) for _, s, t in inputs)
    with torch.no_grad(): tr = torch.jit.trace(m.eval(), ex)
    ml = ct.convert(tr, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS17, compute_precision=getattr(ct.precision, PREC),
        inputs=[ct.TensorType(n, s, t) for n, s, t in inputs], outputs=[ct.TensorType(n, dtype=t) for n, t in outputs], skip_model_load=True)
    if PREC == "FLOAT32":
        p = PackInt8(quantized()); ml = _apply_graph_pass(ml, p, skip_model_load=True); print(name, "int8 tensors", p.done, "left", p.left)
    ml.save(str(ROOT / f"build/{name}{SUFFIX}.mlpackage")); print("saved", name)

if __name__ == "__main__":
    sd = load_state(); g = GreedyTdt(sd); f, i = np.float32, np.int32
    convert(Decoder(sd), "decoder", [("tokens", (4, 2), i), ("language", (1,), i), ("h", (4, 512), f), ("c", (4, 512), f)], [("projected", f), ("h_out", f), ("c_out", f)])
    convert(Joint(sd, g.allowed), "joint", [("encoder", (1, 512), f), ("decoder", (4, 512), f), ("language", (1,), i)], [("token_logprobs", f), ("duration_logprobs", f)])
