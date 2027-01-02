"""Telegram's paragraph model (tinypar) as Core ML: sentences in, the chance of a space, a new line or a new paragraph before each."""
import json, struct
from pathlib import Path
import coremltools as ct, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).parent
OUT = ROOT / "build/par"; OUT.mkdir(parents=True, exist_ok=True)
SENTS, GRAMS, PARTS = 64, (32, 256, 32), 3  # the head, body and tail of a sentence, as letter groups
BUCKETS, D = 8192, 160


def read(path):
    """(header, {name: tensor})"""
    b = open(path, "rb").read(); assert b[:8] == b"TPAR4\0\0\0"
    n = struct.unpack("<I", b[8:12])[0]; h = json.loads(b[12:12 + n]); at = 12 + n; out = {}
    for t in h["tensors"]:
        size = int(np.prod(t["shape"]))
        if t["dtype"] == "q4g64":
            p = np.frombuffer(b, np.uint8, t["n_packed"], at); at += t["n_packed"]
            sc = np.frombuffer(b, "<f2", t["n_scales"] // 2, at).astype(np.float32); at += t["n_scales"]
            v = (np.stack([p & 15, p >> 4], 1).reshape(-1)[:size].astype(np.float32) - 8) * np.repeat(sc, 64)[:size]
        else:
            assert t["dtype"] == "f16"; v = np.frombuffer(b, "<f2", size, at).astype(np.float32); at += t["n_bytes"]
        out[t["name"]] = torch.tensor(np.array(v, np.float32).reshape(t["shape"]))
    assert at == len(b); return h, out


class Par(nn.Module):
    """grams [S, sum(GRAMS)] ids (BUCKETS = none), scalars [S, 15], language [1], mask [S] -> [S, 3]"""
    def __init__(self, s):
        super().__init__()
        for k, v in s.items(): self.register_buffer(k.replace(".", "_"), v)
        self.register_buffer("table", torch.cat([s["emb.weight"], torch.zeros(1, 64)]))

    def lin(self, x, p): return F.linear(x, getattr(self, p + "_weight"), getattr(self, p + "_bias"))
    def norm(self, x, p): return F.layer_norm(x, x.shape[-1:], getattr(self, p + "_weight"), getattr(self, p + "_bias"))

    def forward(self, grams, scalars, language, mask):
        e = self.table[grams]; there = (grams < BUCKETS).float(); bags, at = [], 0
        for g in GRAMS:
            bags.append(e[:, at:at + g].sum(1) / there[:, at:at + g].sum(1, keepdim=True).clamp(min=1)); at += g
        x = torch.cat(bags + [scalars, self.lang_emb_weight[language].expand(SENTS, 16)], 1)
        gelu = lambda v: F.gelu(v, approximate="tanh")
        h = gelu(self.norm(self.lin(x, "in_proj_0"), "in_proj_1")) + self.pos_emb_weight
        hide = (1 - mask)[None, None] * -1e4
        for i in range(4):
            p = f"encoder_layers_{i}_"
            q, k, v = (t.reshape(SENTS, 4, 40).transpose(0, 1) for t in
                       F.linear(self.norm(h, p + "norm1"), getattr(self, p + "self_attn_in_proj_weight"), getattr(self, p + "self_attn_in_proj_bias")).split(D, 1))
            a = torch.softmax(q @ k.transpose(1, 2) * 40 ** -0.5 + hide, -1)
            h = h + self.lin((a @ v).transpose(0, 1).reshape(SENTS, D), p + "self_attn_out_proj")
            h = h + self.lin(gelu(self.lin(self.norm(h, p + "norm2"), p + "linear1")), p + "linear2")
        pair = torch.cat([torch.cat([h[:1], h[:-1]]), h], 1)
        return torch.softmax(self.lin(gelu(self.lin(self.norm(pair, "head_0"), "head_1")), "head_3"), -1)


if __name__ == "__main__":
    h, s = read(ROOT / "upstream/models/tinypar.tpar")
    ex = (torch.full((SENTS, sum(GRAMS)), BUCKETS, dtype=torch.int32), torch.zeros(SENTS, 15), torch.zeros(1, dtype=torch.int32), torch.ones(SENTS))
    with torch.no_grad(): t = torch.jit.trace(Par(s).eval(), ex)
    m = ct.convert(t, inputs=[ct.TensorType(n, e.shape, np.int32 if e.dtype == torch.int32 else np.float32) for n, e in zip(("grams", "scalars", "language", "mask"), ex)],
                   outputs=[ct.TensorType("breaks", dtype=np.float32)], minimum_deployment_target=ct.target.iOS17, convert_to="mlprogram")
    m.save(str(OUT / "fp16.mlpackage")); (OUT / "languages.json").write_text(json.dumps(h["meta"]["lang_list"]))
    print("saved")
