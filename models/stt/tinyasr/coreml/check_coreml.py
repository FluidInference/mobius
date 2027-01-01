"""check_coreml.py MODE UNIT [LANG_PREFIX]: Core ML vs the padded PyTorch reference (cached), transcripts, latency."""
import sys, time
import coremltools as ct, numpy as np, torch
from common import WINDOW, clips, metrics, pad, round_up
from score import Rate
from reference import ROOT, GreedyTdt, fbank, load_state
rt, rc = Rate(), Rate()
mode, unit = sys.argv[1:3]
only = sys.argv[3] if len(sys.argv) > 3 else ""
torch.set_num_threads(2)
t0 = time.perf_counter()
ml = ct.models.CompiledMLModel(str(ROOT / f"build/encoder-{mode}.mlmodelc"), getattr(ct.ComputeUnit, unit))
load = time.perf_counter() - t0
greedy, cos, err, same, n_all, diffs, last = GreedyTdt(load_state()), [], [], 0, 0, [], None
for name, lang, x, human in clips():
    ref = ROOT / f"build/ref/{name}.npz"
    if not name.startswith(only) or not ref.exists(): continue
    r, f = np.load(ref), fbank(round_up(x))
    y, m, n = pad(f)
    last = {"features": y, "mask": m, "language": np.array([lang], np.int32)}
    o = ml.predict(last)["encoder"][0, :, 0].T[:n]
    c, e = metrics(o, r["padded"]); cos.append(c); err.append(e)
    tok = greedy(torch.from_numpy(o.astype(np.float32)), lang)
    n_all += 1
    rt.add(human, greedy.text(r["tokens"])); rc.add(human, greedy.text(tok))
    if tok == r["tokens"].tolist(): same += 1
    else: diffs.append(f"   {name}\n     torch  {greedy.text(r['tokens'])}\n     coreml {greedy.text(tok)}")
ts = []
for _ in range(25):
    a = time.perf_counter(); ml.predict(last); ts.append((time.perf_counter() - a) * 1e3)
ts = np.array(ts[5:])
print(f"{mode:10} {unit:11} WER/CER torch {rt} coreml {rc}  load {load:5.1f}s  cos min {min(cos):.6f}  nrmse max {max(err):.4f} mean {np.mean(err):.4f}  tokens same {same}/{n_all}  ms median {np.median(ts):.1f} p90 {np.percentile(ts, 90):.1f}")
print("\n".join(diffs))
