"""convert.py const|skew [iOS17|iOS18] -> build/encoder-<mode>[-ios18].mlpackage (fp16)"""
import sys
import coremltools as ct, numpy as np, torch
from common import WINDOW
from reference import ROOT, load_reference
from ane_encoder import AneEncoder
mode = sys.argv[1]
target = sys.argv[2] if len(sys.argv) > 2 else "iOS17"
suffix = "-ios18" if target == "iOS18" else ""
ref, _ = load_reference()
m = AneEncoder(ref, WINDOW, mode).eval()
s = m.s
ex = (torch.randn(1, 1, WINDOW, 80), torch.ones(1, 1, 1, s), torch.zeros(1, dtype=torch.int32))
with torch.no_grad():
    t = torch.jit.trace(m, ex, check_trace=False)
ml = ct.convert(t, convert_to="mlprogram", minimum_deployment_target=getattr(ct.target, target), compute_precision=ct.precision.FLOAT16,
    inputs=[ct.TensorType("features", ex[0].shape, np.float32), ct.TensorType("mask", ex[1].shape, np.float32), ct.TensorType("language", (1,), np.int32)],
    outputs=[ct.TensorType("encoder", dtype=np.float32)], skip_model_load=True)
ml.save(str(ROOT / f"build/encoder-{mode}{suffix}.mlpackage"))
print("saved", mode)
