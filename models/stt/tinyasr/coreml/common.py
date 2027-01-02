import os
import numpy as np, soundfile as sf
from reference import LANGS, ROOT

WINDOW = 1511  # fbank frames: 752 encoder frames at 50 Hz (a multiple of 8), 15.1 s
CODES = {"hi_in": "hi", "mr_in": "mr", "ur_pk": "ur"}

def clips():
    out = []
    for p in sorted((ROOT / os.environ.get("CLIPS", "audio")).glob("*.wav")):
        x, sr = sf.read(p, dtype="float32"); assert sr == 16000 and x.ndim == 1, p
        out.append((p.stem, LANGS.index(CODES[p.stem[:5]]), x, p.with_suffix(".txt").read_text()))
    return out

def round_up(x):
    """Trailing silence so the encoder gets a multiple of 8 frames; every stack then downsamples evenly."""
    t = (len(x) + 80) // 160
    want = (max(t - 7, 1) + 15) // 16 * 16 + 7
    return np.pad(x, (0, max(0, want * 160 - len(x))))

def pad(f, window=WINDOW):
    """-> features (1, 1, window, 80), mask (1, 1, 1, S), valid output frames"""
    s, v = (window - 7) // 2, (len(f) - 7) // 2
    y = np.full((1, 1, window, 80), np.log(np.finfo(np.float32).eps), np.float32); y[0, 0, :len(f)] = f
    m = np.zeros((1, 1, 1, s), np.float32); m[..., :v] = 1
    return y, m, (v + 1) // 2

def metrics(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), float(np.linalg.norm(a - b) / np.linalg.norm(b))
