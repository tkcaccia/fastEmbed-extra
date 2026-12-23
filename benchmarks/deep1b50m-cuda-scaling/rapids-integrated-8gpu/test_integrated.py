"""Offline tests. No remote services or GPU allocations."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare
import launch
import monitor


class TestIntegrated(unittest.TestCase):
    def test_baselines(self):
        native, nvidia = compare.reference()
        self.assertAlmostEqual(native["stage_sum_s"], 757.038)
        self.assertAlmostEqual(nvidia["stage_sum_s"], 1424.59076348)
        self.assertIsNone(nvidia["trustworthiness"])

    def test_seal(self):
        spec = launch.recipe(45)
        self.assertEqual(spec["archive_sha256"], launch.recipe(35)["archive_sha256"])
        self.assertEqual(spec["flavor"], "rtx-pro-6000x8")
        self.assertTrue(spec["volumes"][0]["read_only"])
        self.assertEqual(len(spec["volumes"]), 2)

    def mocked_worker(self, cards, deadline):
        out = Path("scratch")
        for name in ("samples.csv", "layout.f32", "evaluation-layout.npy"):
            (out/name).write_bytes(b"readback fixture")
        fit = dict(fit_start=1, preprocess_end=3, fit_end=5, callback_epochs=200,
                   total_s=4, quality={}, input_sha256="fixture", init_sha256="fixture",
                   layout_sha256=monitor.digest(out/"layout.f32"), finite_rows=50000000)
        (out / "fit.json").write_text(json.dumps(fit))
        samples = []
        for t in range(1, 5):
            data = {}
            for k in cards:
                used = k == "0" or (t < 3 and (k != "7" or not self.missing))
                data[k] = [4096, 80 if used else 0]
            samples.append((t, 512, data))
        return samples

    def test_monitor(self):
        cards = {str(i): [0, 0] for i in range(8)}
        for self.missing in (False, True):
            with tempfile.TemporaryDirectory() as td:
                env = dict(FIT_LIMIT="60", OUTPUT=td+"/published",
                           IMAGE=launch.IMAGE, BUNDLE_SHA256="fixture")
                old = os.getcwd()
                try:
                    os.chdir(td)
                    with patch.object(monitor, "compute", return_value=""), \
                            patch.object(monitor, "query", return_value="test"), \
                            patch.object(monitor, "snapshot", return_value=cards), \
                            patch.object(monitor, "sample_worker", self.mocked_worker), \
                            patch.dict(os.environ, env), redirect_stdout(io.StringIO()), \
                            patch("traceback.print_exc"):
                        self.assertEqual(monitor.main(), int(self.missing))
                    row = json.loads(Path("published/receipt.json").read_text())
                    self.assertEqual(row["accepted"], not self.missing)
                    self.assertTrue(row["cleanup"])
                    self.assertEqual(row["worker"]["peak_concurrent_vram_gib"], 32)
                    self.assertEqual(row["layout_window"]["active_samples"], [2]+[0]*7)
                finally:
                    os.chdir(old)


if __name__ == "__main__":
    unittest.main()
