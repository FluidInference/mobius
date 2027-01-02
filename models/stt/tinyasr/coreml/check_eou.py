"""CLI=path/to/fluidaudiocli check_eou.py PACK: end-of-turn probabilities, Swift against the runtime: 8 real clips, whole and cut in the middle, each with 0.24 s of their own trailing quiet."""
import os, subprocess, sys, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf
from pathlib import Path
p = sys.argv[1]; d = Path(f"build/{p}/eou"); d.mkdir(exist_ok=True); B = os.environ["CLI"]; names = []
for i in range(8):
    x = sf.read(f"fleurs/en_us-{i+20}.wav", dtype="float32")[0]; v = np.flatnonzero(np.abs(x) > 0.05 * np.abs(x).max()); x = x[:min(v[-1] + 1600, 14 * 16000)]
    for tag, y in (("whole", x), ("cut", x[:len(x) // 2])):
        y = np.concatenate([y, np.zeros(3840, np.float32)]); n = f"{i}-{tag}"; names.append(n); y.tofile(d / f"{n}.f32"); sf.write(d / f"{n}.wav", y, 16000, subtype="FLOAT")
r = dict(l.split("\t") for l in subprocess.run(["rust/target/release/examples/eou", f"upstream/models/{p}.tzf", *[f"0:{d}/{n}.f32" for n in names]], capture_output=True, text=True, check=True).stdout.splitlines())
def swift(n):
    o = subprocess.run([B, "tinyasr-transcribe", str(d / f"{n}.wav"), "--language", "en", "--end-of-turn", "--model-dir", f"build/{p}/models"], capture_output=True, text=True).stdout
    return float(re.search(r"finished: ([\d.]+)", o)[1])
with ThreadPoolExecutor(2) as e: s = dict(zip(names, e.map(swift, names)))
print(p, "largest difference", round(max(abs(s[n] - float(r[n])) for n in names), 3), "same answer", sum((s[n] > .5) == (float(r[n]) > .5) for n in names), "of", len(names))
for t in ("whole", "cut"): print(t, [(s[n], float(r[n])) for n in names if n.endswith(t)])
