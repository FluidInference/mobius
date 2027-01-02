"""Core ML language detector against Telegram's runtime on FLEURS clips: same log-mel in, probabilities compared."""
import json, subprocess
from pathlib import Path
import coremltools as ct, numpy as np, soundfile as sf
ROOT = Path(__file__).parent; OUT = ROOT / "build/lid"; A = OUT / "audio"; A.mkdir(exist_ok=True)
WANT = {"en_us": "en", "ko_kr": "ko", "hi_in": "hi", "mr_in": "mr", "ur_pk": "ur"}
files = []
for l in WANT:
    for w in sorted((ROOT / "fleurs").glob(f"{l}-*.wav"))[:12]:
        x, rate = sf.read(w, dtype="float32")
        assert rate == 16000 and x.ndim == 1, w
        p = A / f"{w.stem}.f32"; p.write_bytes(x.tobytes()); files.append(p)
r = subprocess.run([ROOT / "rust/target/release/examples/lid", ROOT / "upstream/models/tinylid.bin", A, *files], capture_output=True, text=True, check=True).stdout.splitlines()
langs = r[0].split(); rows = [l.split() for l in r[1:]]
names = [x["code"] for x in json.loads((OUT / "languages.json").read_text())]
assert names == langs, "language order differs"
exact, fast = (np.array([list(map(float, x[2:])) for x in rows[i::2]], np.float32) for i in (0, 1))
want = np.array([langs.index(WANT[p.stem.split("-")[0]]) for p in files])
print("Telegram right: padded", (exact.argmax(1) == want).sum(), "unpadded", (fast.argmax(1) == want).sum(), "of", len(files))
for unit in ("CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"):
    m = ct.models.MLModel(str(OUT / "fp16.mlpackage"), compute_units=ct.ComputeUnit[unit]); got = []
    for p, row in zip(files, rows[::2]):
        n = min(int(row[1]), 480000); mask = np.zeros((1, 1500), np.float32); mask[:, :max(1, n // 320)] = 1
        mel = np.fromfile(A / f"{p.stem}.mel", np.float32).reshape(1, 80, 3000)
        got.append(m.predict({"mel": mel, "mask": mask})["probabilities"][0])
    got = np.array(got)
    print(unit, "right", (got.argmax(1) == want).sum(), "| same as Telegram", (got.argmax(1) == exact.argmax(1)).sum(), "| largest probability difference", np.abs(got - exact).max().round(4))
