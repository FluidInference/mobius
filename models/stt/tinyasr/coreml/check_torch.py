"""Stage 1, no Core ML: PyTorch vs shipped Rust runtime, then the cost of padding, then the rewrite."""
import subprocess, sys
import numpy as np, torch
from common import clips, metrics, pad, round_up, WINDOW
from reference import ROOT, GreedyTdt, fbank, load_reference
from ane_encoder import AneEncoder

only = sys.argv[1]
torch.set_num_threads(2)
ref, sd = load_reference()
greedy = GreedyTdt(sd)
out = ROOT / "build/rust"; out.mkdir(parents=True, exist_ok=True)
items = [c for c in clips() if c[0].startswith(only)]
(ROOT / 'build/ref').mkdir(exist_ok=True)
args = []
for name, lang, x, _ in items:
    p = out / f"{name}.f32"; x.astype("<f4").tofile(p); args.append(f"{lang}:{p}")
r = subprocess.run([ROOT / "rust/target/release/examples/dump", ROOT / "upstream/models/hi-mr-ur.tzf", out, *args],
                   capture_output=True, text=True, check=True).stdout
rust = {l.split()[0]: [int(i) for i in (l.split() + [""])[2].split(",") if i] for l in r.splitlines()}
modes = {m: AneEncoder(ref, WINDOW, m).eval() for m in ("const", "skew")}
print(f"{'clip':9} {'sec':>5} | torch vs rust cos/nrmse/tok | padded const vs unpadded torch | padded skew vs unpadded torch")
with torch.no_grad():
    for name, lang, x, _ in items:
        f = fbank(x)
        full = ref(torch.from_numpy(f)[None], lang).numpy()
        rs = np.fromfile(out / f"{name}.enc", "<f4").reshape(-1, 512)
        tok = greedy(torch.from_numpy(full), lang)
        row = [metrics(full[:len(rs)], rs) + (tok == rust[name],)]
        f = fbank(round_up(x))
        if len(f) <= WINDOW:
            want = ref(torch.from_numpy(f)[None], lang).numpy()
            tok8 = greedy(torch.from_numpy(want), lang)
            pf, mask, n = pad(f)
            assert n == len(want), (n, len(want))
            np.savez(ROOT / f"build/ref/{name}.npz", padded=want, tokens=np.array(tok8, dtype=int), full_tokens=np.array(tok, dtype=int))
            for m in modes.values():
                y = m(torch.from_numpy(pf), torch.from_numpy(mask), torch.tensor([lang], dtype=torch.int32))[0, :, 0].T[:n]
                row.append(metrics(y.numpy(), want) + (greedy(y, lang) == tok8,))
        print(f"{name:9} {len(x)/16000:5.1f} | " + " | ".join(" ".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in c) for c in row), flush=True)
