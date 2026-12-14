import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from layout import file_signature, read_grid

RUNNER = Path(__file__).with_name("layout.py")


@unittest.skipUnless(shutil.which("c++"), "C++17 compiler required")
class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.source = self.folder / "fixture.f32"
        self.audit = self.folder / "coordinate-audit.json"
        self.output = self.folder / "bundle"

    def prepare(self, coords):
        raw = b"".join(struct.pack("<2f", *point) for point in coords)
        self.source.write_bytes(raw)
        self.audit.write_text(json.dumps(dict(
            finite_rows=len(coords), dimensions=2, bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest())))
        return len(coords)

    def aggregate(self, rows, *extra):
        return subprocess.run(
            [sys.executable, str(RUNNER), "aggregate", "--input", str(self.source),
             "--audit", str(self.audit), "--output", str(self.output),
             "--rows", str(rows), "--method", "tsne", "--backend", "cpu",
             "--storage", "resident", "--hardware", "Synthetic fixture CPU",
             "--bins", "64", *extra], capture_output=True, text=True)

    def test_duplicate_and_outlying_coordinates_are_counted(self):
        size = self.prepare([(0, 0), (1, 2), (1, 2), (-1000, 75), (0, -85)])
        result = self.aggregate(size)
        self.assertEqual(result.returncode, 0, result.stderr)
        meta = json.loads((self.output / "density.json").read_text())
        grid, digest = read_grid(self.output / "density.u64", 64)
        self.assertEqual(meta["grid_sha256"], digest)
        self.assertEqual(meta["input_extent"], [-1000, 1, -85, 75])
        self.assertEqual(meta["rows"], size)
        self.assertEqual(sum(grid), 5)
        self.assertEqual(meta["coordinate_file_identity"],
                         list(file_signature(self.source.stat())))
        self.assertFalse(meta["sampling"])
        self.assertGreaterEqual(max(grid), 2)

    def test_same_size_mutation_is_rejected(self):
        size = self.prepare([(0, 0), (1, 2)])
        self.source.write_bytes(struct.pack("<4f", 0, 0, 3, 4))
        result = self.aggregate(size)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Coordinate SHA-256 differs", result.stderr)
        self.assertFalse(self.output.exists())

    def test_nonfinite_row_is_rejected(self):
        size = self.prepare([(0, 0), (float("inf"), 2)])
        result = self.aggregate(size)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Nonfinite coordinate at row 2", result.stderr)
        self.assertFalse(self.output.exists())

    def test_wrong_shape_is_rejected(self):
        self.prepare([(0, 0), (1, 2)])
        result = self.aggregate(3)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Terminal audit does not match", result.stderr)

    def test_constant_extreme_float32_coordinates(self):
        size = self.prepare([(3.0e38, -3.0e38)] * 4)
        result = self.aggregate(size)
        self.assertEqual(result.returncode, 0, result.stderr)
        grid, _ = read_grid(self.output / "density.u64", 64)
        self.assertEqual(sum(grid), 4)
        self.assertEqual(max(grid), 4)

    def diagnostics(self):
        return json.loads((self.output / "density.json").read_text())["coordinate_diagnostics"]

    def test_zero_filled_suffix_count_keeps_signed_zero(self):
        rows = self.prepare([(0, 0), (1, 2), (2, 2), (0, -0.0), (-0.0, 0), (0, 0)])
        result = self.aggregate(rows)
        self.assertEqual(result.returncode, 0, result.stderr)
        stats = self.diagnostics()
        self.assertEqual(stats["zero_rows"], 4)
        self.assertEqual(stats["trailing_zero_rows"], 3)
        self.assertEqual(stats["sample_rows"], rows)

    def test_baseline_radius_and_exact_farthest_row(self):
        coords = [(1, 0), (-1, 0), (0, 1), (0, -1)] * 40 + [(100, 100)]
        self.assertEqual(self.aggregate(self.prepare(coords)).returncode, 0)
        stats = self.diagnostics()
        self.assertEqual(stats["sample_center"], [0, 0])
        self.assertEqual(stats["sample_radius_q99"], 1)
        self.assertEqual(stats["farthest_row_one_based"], 161)
        self.assertEqual(stats["farthest_coordinates"], [100, 100])
        self.assertEqual(stats["rows_beyond_twice_q99"], 1)
        self.assertEqual(stats["rows_beyond_fourfold_q99"], 1)

    def test_zero_sample_scale_makes_relative_counts_undefined(self):
        self.assertEqual(self.aggregate(self.prepare([(0, 0)] * 150 + [(4, 0)])).returncode, 0)
        stats = self.diagnostics()
        self.assertEqual(stats["sample_radius_q99"], 0)
        self.assertIsNone(stats["rows_beyond_twice_q99"])
        self.assertEqual(stats["collapsed_axes_one_based"], [2])
        self.assertEqual(stats["farthest_row_one_based"], 151)

    def test_zero_suffix_across_streaming_block_boundary(self):
        rows = self.prepare([(1, 1)] * 261_888 + [(0, 0)] * 512)
        self.assertEqual(self.aggregate(rows).returncode, 0)
        stats = self.diagnostics()
        self.assertEqual(stats["sample_rows"], 8192)
        self.assertEqual(stats["trailing_zero_rows"], 512)
        self.assertEqual(stats["farthest_row_one_based"], 261_889)

    def test_boolean_terminal_shape_is_not_an_integer(self):
        rows = self.prepare([(0, 0)])
        metadata = json.loads(self.audit.read_text())
        metadata["finite_rows"] = True
        self.audit.write_text(json.dumps(metadata))
        result = self.aggregate(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Terminal audit does not match", result.stderr)

    def test_oversized_audit_metadata_rejected(self):
        rows = self.prepare([(0, 0)])
        self.audit.write_bytes(b" " * (1024 * 1024 + 1))
        result = self.aggregate(rows)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("audit exceeds its metadata limit", result.stderr)


if __name__ == "__main__":
    unittest.main()
