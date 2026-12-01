"""Rewrite silu / sigmoid to their exp definitions so the Neural Engine evaluates them exactly.

    sigmoid(x) = 1 / (1 + exp(-x))        silu(x) = x / (1 + exp(-x))

The Neural Engine evaluates the built-in silu and sigmoid ops with a coarse approximation. In the Phonon-2.5
encoder that, and not the weights, the palette layout or accumulation length, is the source of the ANE activation
drift: one feed-forward block alone drifts 0.0075 NRMSE on the ANE with the built-in silu and 0.00065 with the exp
form (GPU: 0.00021). Its exp and division are precise. The rewrite changes neither the math nor any weight constant.
"""
from __future__ import annotations

import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.passes.graph_pass import AbstractGraphPass
from coremltools.converters.mil.mil.passes.helper import block_context_manager


class ExactSigmoidPass(AbstractGraphPass):
    """Replace every silu and sigmoid op with exp, add and real_div."""

    def __init__(self) -> None:
        super().__init__()
        self.counts = {"silu": 0, "sigmoid": 0}

    def apply(self, prog) -> None:
        for f in prog.functions.values():
            self._rewrite(f)

    @block_context_manager
    def _rewrite(self, block) -> None:
        for op in list(block.operations):
            for b in op.blocks:
                self._rewrite(b)
            if op.op_type not in self.counts:
                continue
            x = op.x
            one = np.array(1, dtype=np.float16 if x.dtype == types.fp16 else np.float32)
            den = mb.add(x=mb.exp(x=mb.mul(x=x, y=-one, before_op=op), before_op=op), y=one, before_op=op)
            out = mb.real_div(x=x if op.op_type == "silu" else one, y=den, before_op=op)
            op.enclosing_block.replace_uses_of_var_after_op(
                anchor_op=op, old_var=op.outputs[0], new_var=out, force_replace=True)
            block.remove_ops([op])
            self.counts[op.op_type] += 1
