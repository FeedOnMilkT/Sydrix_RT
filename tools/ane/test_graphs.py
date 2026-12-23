"""The arithmetic of the Neural Engine graphs; running one needs coremltools and the hardware."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import build_graphs
import graphs
import numpy as np
from build_graphs import Spec, Want
from graphs import LIMIT, Projection, Swiglu


def hidden_states(rng, tokens: int, norm: np.ndarray) -> np.ndarray:
    x = rng.normal(size=(tokens, norm.size)).astype(np.float32)
    return x * np.sqrt(norm.size) / np.linalg.norm(x, axis=1, keepdims=True) * norm


def random_swiglu(
    rng, experts: int = 0, max_experts: int = 0, hidden=256, units=768, shrink=1.0
) -> Swiglu:
    n = units * max(experts, 1)
    shapes = ((n, hidden), (n, hidden), (hidden, n))
    norm = rng.uniform(0.5, 2.0, hidden).astype(np.float32) * shrink
    states = rng.normal(size=(64, hidden)).astype(np.float32)
    return Swiglu(
        *(rng.normal(size=s).astype(np.float32) * 0.03 for s in shapes),
        norm,
        states,
        experts,
        max_experts,
    )


class Scales(unittest.TestCase):
    def test_no_input_that_rmsnorm_puts_out_overflows(self):
        rng = np.random.default_rng(1)
        g = random_swiglu(rng)
        g = replace(g, gate=g.gate * 4, up=g.up * 4, norm=g.norm * 8)
        length = np.sqrt(g.norm.size)
        scale = graphs.input_scale(g.norm, [g.gate, g.up])
        for w in (g.gate, g.up):
            worst = w * g.norm
            v = worst / np.linalg.norm(worst, axis=1, keepdims=True) * length
            sums = np.abs((v * g.norm * scale) * w).sum(axis=1)  # no partial sum is larger
            self.assertLessEqual(sums.max(), LIMIT)

    def test_activations_and_outputs_have_headroom(self):
        rng = np.random.default_rng(8)
        g = random_swiglu(rng, experts=2, max_experts=2)
        x = np.concatenate([hidden_states(rng, 512, g.norm), np.full((512, 2), 0.5)], axis=1)
        x = x.astype(np.float32)
        act, out = g.scales()
        for largest in (
            np.abs(g.reference(x)).max() * out,
            np.abs(g.activations(x[:, :256])).max() * act,
        ):
            self.assertLess(largest, LIMIT / 20)
            self.assertGreater(largest, LIMIT / 2000)  # but they do use the range

    def test_one_token_that_excites_a_unit_leaves_no_room_for_a_scale(self):
        g = random_swiglu(np.random.default_rng(9))
        first = g.gate[7] * 1e3  # the state that unit 7 looks for
        g = replace(g, states=np.concatenate([g.states, first[None]]), gate=g.gate * 20)
        g = replace(g, up=np.where(np.arange(768)[:, None] == 7, g.gate, g.up))
        self.assertLess(g.scales()[0], random_swiglu(np.random.default_rng(9)).scales()[0] / 100)

    def test_scales_stay_within_f16(self):
        tiny = np.full(256, 1e-6, np.float32)
        scale = graphs.input_scale(tiny, [np.full((16, 256), 1e-3, np.float32)])
        self.assertTrue(np.isfinite(np.float16(scale)))
        self.assertGreaterEqual(1 / scale, np.finfo(np.float16).tiny)


class Encoding(unittest.TestCase):
    def test_the_second_table_encodes_what_the_first_one_missed(self):
        w = np.random.default_rng(2).normal(size=(64, 512)).astype(np.float32)

        def error(bits):
            total = sum(
                np.take_along_axis(np.repeat(t.astype(np.float32), 16, 0), i.astype(np.int64), 1)
                for t, i in graphs.encode(w, bits)
            )
            return np.linalg.norm(total - w) / np.linalg.norm(w)

        self.assertLess(error((8, 4)), 0.2 * error((8,)))


class OnTheNeuralEngine(unittest.TestCase):
    """The graphs against f32 arithmetic. The limits fail for the framework's own SiLU (5e-3) and
    for inputs that are not scaled up."""

    @classmethod
    def setUpClass(cls):
        try:
            import coremltools  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("no coremltools") from None
        graphs.quiet()

    def error(self, graph, extra=None) -> float:
        import coremltools as ct

        tokens = 64
        x = hidden_states(np.random.default_rng(3), tokens, graph.norm)
        if extra is not None:
            x = np.concatenate([x, extra], axis=1)
        unit = ct.ComputeUnit.CPU_AND_NE
        model = graphs.convert(graph, (8, 4), tokens, compute_units=unit)
        out = model.predict({"x": x.T[None, :, None, :].astype(np.float16)})["y"]
        got = np.asarray(out, np.float32).reshape(-1, tokens).T
        want = graph.reference(x)
        return float(np.linalg.norm(got - want) / np.linalg.norm(want))

    def test_projection_with_a_tiny_norm(self):
        rng = np.random.default_rng(4)
        w = rng.normal(size=(320, 256)).astype(np.float32) * 0.02
        self.assertLess(self.error(Projection(w, np.full(256, 3e-4, np.float32))), 3e-3)

    def test_swiglu(self):
        self.assertLess(self.error(random_swiglu(np.random.default_rng(5))), 3e-3)

    def test_swiglu_with_small_activations(self):
        """As in the first layers of a model; 2e-2 without a scale for the activations."""
        self.assertLess(self.error(random_swiglu(np.random.default_rng(5), shrink=0.05)), 3e-3)

    def test_experts_are_scaled_by_their_channels(self):
        rng = np.random.default_rng(6)
        shares = rng.uniform(0, 0.5, (64, 3)).astype(np.float32)
        shares[::2, 0] = 0
        shares[:, 2] = 100  # no expert reads this channel
        for experts in (1, 2):
            graph = random_swiglu(rng, experts, 3)
            self.assertLess(self.error(graph, shares), 5e-3)


class Manifest(unittest.TestCase):
    def test_parts_side_by_side(self):
        class FakeSdx:
            arch = {"hidden": 256}

            def parts(self, name):
                return [{"shape": [256, 256]}, {"shape": [64, 256]}]

            def layer(self, i):
                return {"ffn": {"kind": "moe", "expert_intermediate": 128}}

        wants = [
            Want("qkv", 3),
            Want("experts", 1, experts=(4, 9)),
            Want("experts", 2, experts=(7,)),
        ]
        spec = Spec(tokens=512, min_tokens={"qkv": 513, "experts": 192}, min_tokens_asleep=700)
        doc = build_graphs.manifest(FakeSdx(), spec, wants, [{"part": "qkv"}], max_experts=3)
        self.assertEqual(
            doc["shares"],
            {
                "qkv": {"min_tokens": 513, "outputs": 320},
                "experts": {"min_tokens": 192, "units": 128, "max_experts": 3},
            },
        )
        self.assertEqual(doc["weight_bits"], 8)
        self.assertEqual(doc["min_tokens_asleep"], 700)
        json.dumps(doc)

    def test_shares_of_an_ffn_end_on_a_super_block(self):
        self.assertEqual(build_graphs.candidate_units(768), [256, 512, 768])
        self.assertEqual(build_graphs.candidate_units(700), [188, 444, 700])

    def test_layers_with_different_units_are_refused(self):
        with self.assertRaises(SystemExit):
            build_graphs.split_units([Want("ffn", 0, units=256), Want("ffn", 1, units=512)])


class CompiledGraph(unittest.TestCase):
    def test_weights_are_where_the_builder_looks_for_them(self):
        try:
            import coremltools  # noqa: F401
        except ImportError:
            self.skipTest("no coremltools")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ffn0.mlmodelc"
            graph = random_swiglu(np.random.default_rng(7))
            graphs.write_coreml(graph, (8, 4), 64, out)
            size = sum(f.stat().st_size for f in out.rglob("weight.bin"))
            self.assertGreater(size, 1.4 * 3 * 256 * 768)  # 12 bits per weight


if __name__ == "__main__":
    unittest.main()
