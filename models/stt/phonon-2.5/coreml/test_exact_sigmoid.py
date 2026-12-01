"""Unit tests for exact_sigmoid.ExactSigmoidPass. Run: uv run python -m unittest test_exact_sigmoid -v"""
import unittest

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.models.utils import _apply_graph_pass

from exact_sigmoid import ExactSigmoidPass

W = np.random.default_rng(0).standard_normal((8, 8)).astype(np.float32)


@mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))], opset_version=ct.target.iOS18)
def _program(x):
    h = mb.linear(x=x, weight=W)
    return mb.add(x=mb.silu(x=h), y=mb.sigmoid(x=h))


def _ops(model) -> list:
    return [op.op_type for op in model._mil_program.functions["main"].operations]


class ExactSigmoidPassTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = ct.convert(_program, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                                compute_precision=ct.precision.FLOAT32, pass_pipeline=ct.PassPipeline.EMPTY)
        self.p = ExactSigmoidPass()
        self.out = _apply_graph_pass(self.model, self.p, spec_version=ct._SPECIFICATION_VERSION_IOS_18)

    def test_rewrites_every_silu_and_sigmoid(self) -> None:
        self.assertEqual(self.p.counts, {"silu": 1, "sigmoid": 1})
        ops = _ops(self.out)
        self.assertNotIn("silu", ops)
        self.assertNotIn("sigmoid", ops)
        # silu and sigmoid share exp(-h) here, which Core ML may merge; each keeps its own division.
        self.assertEqual(ops.count("real_div"), 2)
        self.assertIn("exp", ops)

    def test_leaves_weights_unchanged(self) -> None:
        consts = [op.outputs[0].val for op in self.out._mil_program.functions["main"].operations
                  if op.op_type == "const" and np.shape(op.outputs[0].val) == W.shape]
        self.assertEqual(len(consts), 1)
        np.testing.assert_array_equal(consts[0], W)

    def test_matches_the_definitions(self) -> None:
        x = np.random.default_rng(1).standard_normal((4, 8)).astype(np.float32) * 4
        h = x.astype(np.float64) @ W.T.astype(np.float64)
        expected = h / (1 + np.exp(-h)) + 1 / (1 + np.exp(-h))
        got = list(self.out.predict({"x": x}).values())[0]
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
