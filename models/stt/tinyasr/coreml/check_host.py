"""check_host.py LANG: search vs runtime on identical encoder output, then WER over every clip, long ones included."""
import os, subprocess, sys
import numpy as np
from common import clips
from host import TinyAsr
from reference import LANGS, ROOT, TEXT
from score import Rate
only = sys.argv[1]; items = [c for c in clips() if c[0].startswith(only)]
tmp = ROOT / f"build/host-{only}"; tmp.mkdir(exist_ok=True); a = []; b = []
for n, l, x, _ in items:
    x.astype("<f4").tofile(tmp / f"{n}.f32"); a.append(f"{l}:{tmp / (n + '.f32')}"); b.append(f"{LANGS[l]}:{tmp / (n + '.f32')}")
ex, M = ROOT / "rust/target/release/examples", ROOT / "upstream/models"
run = lambda *c, **e: subprocess.run([str(i) for i in c], capture_output=True, text=True, check=True, env={**os.environ, **e}).stdout.splitlines()
ids = lambda ls: {l.split()[0]: [int(i) for i in (l.split() + [""])[2].split(",") if i] for l in ls}
r1, r4 = ids(run(ex / "dump", M / "hi-mr-ur.tzf", tmp, *a, BEAM="1")), ids(run(ex / "dump", M / "hi-mr-ur.tzf", tmp, *a, BEAM="4"))
full = dict(l.split("\t") for l in run(ex / "long", M / "hi-mr-ur.tzf", M / "silero_vad.onnx", 4, *b))
m = TinyAsr(); g = s = 0; R = {k: [Rate(), Rate()] for k in ("ours greedy", "ours beam", "telegram beam", "telegram long path")}
for n, l, x, human in items:
    e = np.fromfile(tmp / f"{n}.enc", "<f4").reshape(-1, 512)
    g += m.greedy(e, l)[0] == r1[n]; s += m.beam(e, l)[0] == r4[n]
    j = int(len(x) > 15.1 * 16000)
    text = "".join(m.tokens[i] for i in r4[n]).replace("▁", " ")
    for k, t in zip(R, (m.transcribe(x, l, False), m.transcribe(x, l), text, full[n])): R[k][j].add(human, t)
longs = sum(len(c[2]) > 15.1 * 16000 for c in items)
print(f"{only}: same tokens as runtime on its encoder output: greedy {g}/{len(items)}, beam {s}/{len(items)}")
for k, (p, q) in R.items(): print(f"   {k:20} short({len(items) - longs}) {p}   long({longs}) {q if longs else '-'}")
