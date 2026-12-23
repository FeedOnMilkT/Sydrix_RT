"""The Core AI graphs; building them needs coreai-build (Xcode 27)."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import coreai_ffn
import numpy as np
from graphs import Swiglu


def toy(rng, hidden=256, units=512):
    shapes = ((units, hidden),) * 2 + ((hidden, units),)
    matrices = (rng.normal(size=s).astype(np.float32) * 0.05 for s in shapes)
    states = rng.normal(size=(16, hidden)).astype(np.float32)
    return Swiglu(*matrices, np.ones(hidden, np.float32), states)


class Text(unittest.TestCase):
    def test_graph_has_a_convolution_per_table_and_names_its_surfaces(self):
        text = coreai_ffn.mlir(toy(np.random.default_rng(0)), (8, 4), 256)
        self.assertEqual(text.count("coreai.conv2d"), 6)  # two tables per matrix
        self.assertEqual(text.count("coreai.lut_to_dense"), 6)
        self.assertIn('{coreai.name = "x"}', text)
        self.assertIn('{coreai.name = "y"}', text)
        self.assertIn("tensor<512x256x1x1xui8>", text)
        self.assertIn("tensor<32x1x1x1x256x1xf16>", text)  # one table per 16 rows

    def test_four_bit_tables_have_sixteen_entries(self):
        text = coreai_ffn.mlir(toy(np.random.default_rng(0)), (4,), 256)
        self.assertIn("tensor<32x1x1x1x16x1xf16>", text)
        self.assertIn("xui4>", text)


@unittest.skipUnless(
    shutil.which("xcrun")
    and subprocess.run(["xcrun", "--find", "coreai-build"], capture_output=True).returncode == 0,
    "no coreai-build",
)
class Compiled(unittest.TestCase):
    def test_placement_is_read_back(self):
        arch = coreai_ffn.architecture()
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            text = coreai_ffn.mlir(toy(rng), (8, 4), 256)
            ne = coreai_ffn.compile(text, tmp / "ne.aimodelc", arch)
            self.assertTrue(coreai_ffn.fully_on_neural_engine(ne))
            source = tmp / "g.aimodel"
            (tmp / "g.mlir").write_text(text)
            coreai_ffn._run("package", str(tmp / "g.mlir"), "-o", str(source))
            for preferred in ("gpu", "none"):
                out = tmp / preferred
                coreai_ffn._run(
                    "compile",
                    str(source),
                    "--output",
                    str(out),
                    "--preferred-compute",
                    preferred,
                    "--architecture",
                    arch,
                )
                (made,) = out.glob("*.aimodelc")
                self.assertFalse(coreai_ffn.fully_on_neural_engine(made), preferred)

    def test_a_graph_with_an_operation_the_engine_cannot_run_is_refused(self):
        t = "tensor<1x64x1x256xf16>"
        text = f"""module {{
  coreai.graph @main(%x: {t} {{coreai.name = "x"}}) -> ({t} {{coreai.name = "y"}}) {{
    %w = coreai.constant dense<0.5> : tensor<64x64x1x1xf16>
    %s = coreai.constant dense<1> : tensor<2xui32>
    %g = coreai.constant dense<1> : tensor<ui32>
    %0 = coreai.conv2d %x, %w, %s, %s, %g : ({t}, tensor<64x64x1x1xf16>, tensor<2xui32>,
        tensor<2xui32>, tensor<ui32>) -> {t}
    %1 = coreai.modulo %0, %0 : ({t}, {t}) -> {t}
    coreai.output %1 : {t}
  }}
}}
"""
        with tempfile.TemporaryDirectory() as tmp:
            model = coreai_ffn.compile(text, Path(tmp) / "m.aimodelc", coreai_ffn.architecture())
            self.assertFalse(coreai_ffn.fully_on_neural_engine(model))


if __name__ == "__main__":
    unittest.main()
