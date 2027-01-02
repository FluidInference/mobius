"""PACK=.. check_units.py NAME CLIP UNIT...: encoder output per compute unit against the Rust runtime's, on a clip check_zap.py has run."""
import sys, numpy as np, coremltools as ct, packs
from common import metrics, pad
from reference import fbank
p = packs.BUILD / "rust" / sys.argv[2]; x = np.fromfile(f"{p}.f32", "<f4"); want = np.fromfile(f"{p}.enc", "<f4").reshape(-1, 512); f, m, n = pad(fbank(x))
for u in sys.argv[3:]:
    o = ct.models.CompiledMLModel(str(packs.BUILD / f"models/{sys.argv[1]}.mlmodelc"), getattr(ct.ComputeUnit, u)).predict({"features": f, "mask": m, "language": np.array([0], np.int32)})["encoder"][0, :, 0].T[:n]
    print(sys.argv[1], u, "cos %.5f nrmse %.4f" % metrics(o, want), "max", float(np.abs(o).max()), flush=True)
