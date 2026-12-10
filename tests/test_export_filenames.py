"""transformers.js dtype → filename contract for the shipped ONNX graphs."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ROOT / "sizes.json"

# DEFAULT_DTYPE_SUFFIX_MAPPING in transformers.js: fp16 → _fp16, q8 → _quantized,
# q4f16 → _q4f16. Wrong suffix = silent fallback to a different file.
REQUIRED = ("model_fp16.onnx", "model_quantized.onnx", "model_q4f16.onnx")


class ExportFilenameContract(unittest.TestCase):
    def test_sizes_json_lists_required_graphs(self):
        self.assertTrue(SIZES.exists(), f"missing {SIZES}; run the export first")
        sizes = json.loads(SIZES.read_text())
        for name in REQUIRED:
            self.assertIn(name, sizes, f"{name} missing from sizes.json")
            self.assertGreater(float(sizes[name]), 0.0, f"{name} maps to zero MB")


if __name__ == "__main__":
    unittest.main()
