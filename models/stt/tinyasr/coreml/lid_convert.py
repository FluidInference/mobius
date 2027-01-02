"""Telegram's spoken-language detector (tinylid, a Whisper-tiny encoder with attention pooling) as Core ML."""
import json
from pathlib import Path
import coremltools as ct, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import lid_weights

ROOT = Path(__file__).parent
MODEL = ROOT / "upstream/models/tinylid.bin"
OUT = ROOT / "build/lid"; OUT.mkdir(parents=True, exist_ok=True)
D, HEADS, MELS, FRAMES = 384, 6, 80, 3000


def sinusoids():
    """Whisper's fixed positions, which the runtime computes instead of storing."""
    inc = np.exp(-np.log(10000) / (D // 2 - 1) * np.arange(D // 2)); a = np.arange(FRAMES // 2)[:, None] * inc
    return torch.tensor(np.concatenate([np.sin(a), np.cos(a)], 1), dtype=torch.float32)


class Layer(nn.Module):
    def __init__(self, s, p):
        super().__init__()
        def lin(name, bias=True):
            w = s[f"{p}.{name}.weight"]; m = nn.Linear(w.shape[1], w.shape[0], bias=bias)
            m.weight.data = w.float()
            if bias: m.bias.data = s[f"{p}.{name}.bias"].float()
            return m
        def norm(name):
            m = nn.LayerNorm(D); m.weight.data = s[f"{p}.{name}.weight"].float(); m.bias.data = s[f"{p}.{name}.bias"].float(); return m
        self.q, self.k, self.v, self.o = lin("self_attn.q_proj"), lin("self_attn.k_proj", False), lin("self_attn.v_proj"), lin("self_attn.out_proj")
        self.n1, self.n2, self.f1, self.f2 = norm("self_attn_layer_norm"), norm("final_layer_norm"), lin("fc1"), lin("fc2")

    def forward(self, x):
        h = self.n1(x); t = h.shape[1]
        q, k, v = (m(h).reshape(1, t, HEADS, D // HEADS).transpose(1, 2) for m in (self.q, self.k, self.v))
        a = torch.softmax(q @ k.transpose(-1, -2) * (D // HEADS) ** -0.5, -1)
        x = x + self.o((a @ v).transpose(1, 2).reshape(1, t, D))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class Lid(nn.Module):
    """mel [1, 80, 3000] and mask [1, 1500] (1 where there was audio) -> probabilities [1, languages]."""
    def __init__(self, s):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(MELS, D, 3, padding=1), nn.Conv1d(D, D, 3, stride=2, padding=1)
        for m, n in ((self.c1, "conv1"), (self.c2, "conv2")):
            m.weight.data, m.bias.data = s[f"encoder.{n}.weight"].float(), s[f"encoder.{n}.bias"].float()
        self.register_buffer("pos", s["encoder.embed_positions.weight"].float()[None])
        self.layers = nn.ModuleList(Layer(s, f"encoder.layers.{i}") for i in range(4))
        self.ln, self.norm = nn.LayerNorm(D), nn.LayerNorm(D)
        for m, n in ((self.ln, "encoder.layer_norm"), (self.norm, "norm")):
            m.weight.data, m.bias.data = s[f"{n}.weight"].float(), s[f"{n}.bias"].float()
        self.attn, self.head = nn.Linear(D, 1), nn.Linear(D, s["head.weight"].shape[0])
        for m, n in ((self.attn, "attn"), (self.head, "head")):
            m.weight.data, m.bias.data = s[f"{n}.weight"].float(), s[f"{n}.bias"].float()

    def forward(self, mel, mask):
        x = F.gelu(self.c2(F.gelu(self.c1(mel)))).transpose(1, 2) + self.pos
        for l in self.layers: x = l(x)
        x = self.ln(x)
        w = torch.softmax(self.attn(x)[..., 0] - (1 - mask) * 1e4, -1)
        return torch.softmax(self.head(self.norm((w[:, None] @ x)[:, 0])), -1)


if __name__ == "__main__":
    codes, state, filters, _ = lid_weights.read(MODEL)
    model = Lid(state | {"encoder.embed_positions.weight": sinusoids()}).eval()
    mel, mask = torch.zeros(1, MELS, FRAMES), torch.ones(1, FRAMES // 2)
    with torch.no_grad(): traced = torch.jit.trace(model, (mel, mask))
    m = ct.convert(traced, inputs=[ct.TensorType("mel", mel.shape, np.float32), ct.TensorType("mask", mask.shape, np.float32)],
                   outputs=[ct.TensorType("probabilities", dtype=np.float32)], minimum_deployment_target=ct.target.iOS17,
                   compute_precision=ct.precision.FLOAT16, convert_to="mlprogram")
    m.save(str(OUT / "fp16.mlpackage"))
    rename = {"ckb": "ku-Sorani", "kmr": "ku-Kurmanji"}  # as Telegram's runtime names them
    codes = [[",".join(rename.get(x, x) for x in part.split(",")) for part in c.split("\0")] for c in codes]
    filters.tofile(OUT / "mel_filters.f32")
    (OUT / "languages.json").write_text(json.dumps([{"code": c[0], "close": c[1].split(",") if len(c) > 1 else []} for c in codes], indent=1))
    print("saved", len(codes), "languages")
