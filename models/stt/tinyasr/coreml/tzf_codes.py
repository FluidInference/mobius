"""The shipped file's integer codes and scales, and a pass that stores INT8 weights exactly (iOS 16+ op)."""
import gzip, math, sys
import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
from coremltools.converters.mil.mil.passes.helper import block_context_manager
from reference import ROOT
sys.path.insert(0, str(ROOT / "upstream/train"))
from model_io import Reader, unpack_codes

def quantized(path=ROOT / "upstream/models/hi-mr-ur.tzf.gz"):
    """{name: (bits, codes int8 [rows, cols], scales float32 [rows, groups], group)}; layout as model_io.read_tzf"""
    r, out = Reader(gzip.open(path, "rb").read()), {}
    r.take(4)
    for _ in range(r.number("I")): r.string(); r.number("i")
    for _ in range(r.number("I")): r.string(); r.string()
    for _ in range(r.number("I")):
        name, kind, nd = r.string(), r.number("B"), r.number("B")
        shape = [r.number("I") for _ in range(nd)]
        if kind == 0:
            r.align(); r.take(4 * math.prod(shape)); continue
        bits, group, st = r.number("B"), r.number("I"), r.number("B")
        rows, cols = shape[0], math.prod(shape[1:]); padded = (cols + group - 1) // group * group
        r.align(); codes = unpack_codes(r.take((rows * padded * bits + 7) // 8), bits)[:rows * padded].reshape(rows, padded)[:, :cols]
        r.align(); scales = np.frombuffer(r.take(rows * padded // group * (2 if st else 4)), "<f2" if st else "<f4").astype(np.float32).reshape(rows, -1)
        out[name] = (bits, codes.astype(np.int8), scales, group)
    return out

class PackInt8(AbstractGraphPass):
    """Replace fp32 constants equal to codes * per-row scale, bit for bit."""
    def __init__(self, q):
        self.items, self.done, self.left = [v for v in q.values() if v[0] == 8 and v[2].shape[1] == 1], 0, []
    @block_context_manager
    def _run(self, block):
        for op in list(block.operations):
            v = op.outputs[0].val if op.op_type == "const" else None
            if not isinstance(v, np.ndarray) or v.dtype != np.float32 or v.size < 2048: continue
            flat = v.reshape(v.shape[0], -1)
            for _, codes, scales, _ in self.items:
                # the runtime file pads the vocabulary with unused rows
                if codes.shape[1] == flat.shape[1] and len(codes) >= len(flat) and np.array_equal(codes[:len(flat)] * scales[:len(flat)], flat):
                    new = mb.constexpr_affine_dequantize(quantized_data=codes[:len(flat)].reshape(v.shape), zero_point=np.zeros(len(flat), np.int8),
                                                         scale=scales[:len(flat), 0], axis=np.int32(0), before_op=op, name=op.name + "_int8")
                    block.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=new, force_replace=True)
                    block.remove_ops([op]); self.done += 1; break
            else: self.left.append((op.name, v.shape))
    def apply(self, prog):
        for f in prog.functions.values(): self._run(f)
