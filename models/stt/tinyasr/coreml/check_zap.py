"""PACK=ko check_zap.py WAV...: PyTorch Zapformer rewrite (window, masked) against the Rust runtime's encoder output."""
import subprocess, sys
import numpy as np, soundfile as sf, torch
import packs
sys.path.insert(0, str(packs.ROOT / "upstream/train"))
import model_io
from common import WINDOW, metrics, pad, round_up
from reference import fbank
from zap_encoder import ZapEncoder
_, state = model_io.read_tzf(str(packs.TZF))
sd = {k: torch.from_numpy(np.array(v, dtype=np.float32)) for k, v in state.items()}
m = ZapEncoder(sd, packs.RC, WINDOW).eval(); out = packs.BUILD / "rust"; out.mkdir(exist_ok=True)
for w in sys.argv[1:]:
    x = round_up(sf.read(w, dtype="float32")[0]); f = fbank(x)
    if len(f) > WINDOW: print(w, "too long"); continue
    p = out / (w.split("/")[-1][:-4] + ".f32"); x.astype("<f4").tofile(p)
    r = subprocess.run([packs.ROOT / "rust/target/release/examples/dump", packs.TZF, out, f"0:{p}"], capture_output=True, text=True, check=True).stdout
    want = np.fromfile(p.with_suffix(".enc"), "<f4").reshape(-1, 512); pf, mask, n = pad(f)
    with torch.no_grad(): y = m(torch.from_numpy(pf), torch.from_numpy(mask), torch.tensor([0], dtype=torch.int32))[0, :, 0].T[:n].numpy()
    print(w, len(want), n, "cos %.6f nrmse %.5f" % metrics(y[:len(want)], want))
