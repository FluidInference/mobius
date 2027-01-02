"""pack_int4.py: store the shipped INT4/INT8 codes and scales in build/encoder-skew-ios18 -> encoder-skew-int4.

Lossless: a weight is replaced only if codes * scales, rounded to fp16, equals the fp16 weight bit for bit.
"""
import math, sys
import coremltools as ct, numpy as np
from coremltools.converters.mil.mil import Builder as mb, types
from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
from coremltools.converters.mil.mil.passes.helper import block_context_manager
from coremltools.models.utils import _apply_graph_pass
from reference import ROOT
sys.path.insert(0, str(ROOT / "upstream/train"))
import model_io

def read_codes(path):
    """{tensor name: (bits, codes [rows, cols], scales [rows, blocks], block)} via upstream's own reader."""
    raw, orig = [], model_io.unpack_codes
    model_io.unpack_codes = lambda b, bits: raw.append(orig(b, bits)) or raw[-1]
    config, state = model_io.read_tzf(path)
    out, it = {}, iter(raw)
    for name, st in config["tensor_storage"].items():
        if st["kind"] != "quantized": continue
        w, group = state[name], st["group"]
        rows, cols = w.shape[0], math.prod(w.shape[1:])
        padded = (cols + group - 1) // group * group
        codes = next(it)[:rows * padded].reshape(rows, padded)[:, :cols]
        # Core ML blocks must divide the axis: split a source group into equal parts sharing its scale
        block = cols if cols <= group else math.gcd(group, cols)
        flat = w.reshape(rows, cols)
        c, v = codes.reshape(rows, -1, block), flat.reshape(rows, -1, block)
        pick = np.abs(c).argmax(-1)[..., None]
        code = np.take_along_axis(c, pick, -1)[..., 0]; val = np.take_along_axis(v, pick, -1)[..., 0]
        scales = np.where(code == 0, np.float32(1e-3), val / np.where(code == 0, 1, code)).astype(np.float16)
        out[name] = (st["bits"], codes, scales, block)
    return out

class Pack(AbstractGraphPass):
    def __init__(self, table): self.table, self.done, self.left = table, [0, 0], []
    @block_context_manager
    def _run(self, block):
        for op in list(block.operations):
            if op.op_type != "const" or op.outputs[0].val is None: continue
            v = op.outputs[0].val
            if not isinstance(v, np.ndarray) or v.dtype != np.float16 or v.size < 2048: continue
            hit = self.table.get(v.reshape(v.shape[0], -1).tobytes()) if v.ndim == 4 else None
            if hit is None:
                self.left.append((op.name, v.shape)); continue
            bits, codes, scales, blk = hit
            codes = codes.reshape(v.shape)
            if scales.shape[1] == 1: scales = scales.reshape(-1, 1, 1, 1)
            else:
                assert v.shape[2:] == (1, 1), v.shape
                scales = scales[..., None, None]
            full = np.repeat(scales, blk, 1)[..., :1, :1] if scales.shape[1] > 1 else scales
            assert np.array_equal((codes * full.astype(np.float32)).astype(np.float16), v), op.name
            dt = types.np_int4_dtype if bits == 4 else np.int8
            new = mb.constexpr_blockwise_shift_scale(data=codes.astype(np.int8).astype(dt), scale=scales, before_op=op, name=op.name + "_packed")
            block.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=new, force_replace=True)
            block.remove_ops([op]); self.done[bits == 8] += v.size
    def apply(self, prog):
        for f in prog.functions.values(): self._run(f)

def pack(m, path):
    table = {}
    for name, (bits, codes, scales, blk) in read_codes(path).items():
        if not name.startswith(("encoder.", "encoder_embed.")): continue
        w = (codes * np.repeat(scales, blk, 1).astype(np.float32)).astype(np.float16)
        table[w.tobytes()] = (bits, codes, scales, blk)
    p = Pack(table)
    out = _apply_graph_pass(m, p, skip_model_load=True)
    print(f"packed int4 {p.done[0]/1e6:.2f}M, int8 {p.done[1]/1e6:.2f}M; left fp16 {sum(math.prod(s) for _, s in p.left)/1e6:.2f}M in {len(p.left)}")
    for n, s in sorted(p.left, key=lambda q: -math.prod(q[1]))[:8]: print("  ", n, s)
    return out

if __name__ == "__main__":
    pack(ct.models.MLModel(str(ROOT / "build/encoder-skew-ios18.mlpackage"), skip_model_load=True), ROOT / "upstream/models/hi-mr-ur.tzf.gz").save(str(ROOT / "build/encoder-skew-int4.mlpackage"))
