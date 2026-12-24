import unittest

import fake_sdx
from sdx_file import Sdx


class Products(unittest.TestCase):
    def shapes(self, sdx: Sdx) -> set[tuple[int, int]]:
        return set(sdx.products().values())

    def test_a_hybrid_with_dense_ffns(self):
        sdx = fake_sdx.qwen35()
        self.assertEqual(
            self.shapes(sdx),
            {(16448, 2560), (10240, 2560), (2560, 4096), (18432, 2560), (2560, 9216)},
        )
        # Row parts are one matrix; every layer has its own: mixer, attn.o, gate_up, down.
        self.assertEqual(sdx.products()["layers.0.attn.proj"], (16448, 2560))
        self.assertEqual(len(sdx.products()), 32 * 4)

    def test_layers_with_one_sub_block_each(self):
        sdx = fake_sdx.nemotron()
        self.assertEqual(
            self.shapes(sdx),
            {(17504, 3136), (3136, 7680), (7168, 3136), (3136, 5120), (12544, 3136), (3136, 12544)},
        )
        self.assertNotIn("layers.1.attn.o", sdx.products())  # an FFN layer has no mixer
        self.assertNotIn("layers.0.ffn.up", sdx.products())  # and a Mamba-2 layer no FFN

    def test_experts_are_not_products_and_nothing_but_matrices_is(self):
        sdx = fake_sdx.sdx(
            64,
            [
                {"mixer": {"kind": "gqa"}, "ffn": {"kind": "moe"}},
                {"mixer": None, "ffn": {"kind": "dense"}},
            ],
            [
                ("layers.0.attn.qkv", "q4_k", [96, 64]),
                ("layers.0.attn.q_norm", "f32", [16]),  # not a matrix
                ("layers.0.attn.conv", "f32", [96, 4]),  # not quantized
                ("layers.0.ffn.experts.gate_up", "q4_k", [4096, 64]),  # stacked experts
                ("layers.0.ffn.router", "f32", [8, 64]),
                ("layers.1.ffn.up", "q4_k", [128, 64]),
                ("mtp.0.attn.qkv", "q4_k", [96, 64]),  # no prefill goes through it
                ("lm_head", "q6_k", [1000, 64]),
            ],
        )  # fmt: skip
        self.assertEqual(
            sdx.products(), {"layers.0.attn.qkv": (96, 64), "layers.1.ffn.up": (128, 64)}
        )

    def test_a_pattern_of_layers_that_repeats(self):
        sdx = fake_sdx.sdx(
            64,
            [],
            [("layers.5.ffn.up", "q4_k", [128, 64])],
        )
        moe = {"mixer": None, "ffn": {"kind": "moe"}}
        sdx.header["arch"]["layers"] = {"pattern": [moe], "repeat": 6}
        self.assertEqual(sdx.products(), {})


if __name__ == "__main__":
    unittest.main()
