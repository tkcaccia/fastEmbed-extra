"""Small CPU tests. No GPU allocation or input download."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit import check_builds, check_features, np, resource_totals, scan_graph


class Audit(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.x = np.array([0, 1, 3, 7, 8], "<f4")[:, None]
        self.ids = np.array([[2, 3], [1, 3], [2, 1], [5, 3], [4, 3]], "<u4")
        self.dist = np.abs(self.x - self.x[self.ids-1, 0])
        self.ref = {1: {2, 3}, 2: {1, 3}, 3: {1, 2}, 4: {3, 5}}

    def scan(self):
        self.ids.tofile(self.root / "knn.indices.u32")
        self.dist.tofile(self.root / "knn.distances.f32")
        return scan_graph(self.root, 5, 2, block=2)[:2]

    def test_build_identity(self):
        with Path(__file__).with_name("replay-pins.csv").open(newline="") as f:
            packages = {p.pop("package"): dict(p, native_sha256="a"*64)
                        for p in csv.DictReader(f)}
        fit = dict(protocol="file-backed-knn-replay", packages=packages)
        self.assertEqual(check_builds(fit), packages)
        self.assertRaises(ValueError, check_builds, {"versions": {}})
        self.assertRaises(ValueError, check_builds, dict(fit, protocol="original"))
        packages["fastEmbedR"]["native_sha256"] = "bad"
        self.assertRaises(ValueError, check_builds, fit)
        packages["fastEmbedR"]["native_sha256"] = "b"*64
        packages["faissR"]["revision"] = "c"*40
        self.assertRaises(ValueError, check_builds, fit)

    def test_quality(self):
        i, d = self.scan()
        score = check_features(self.x, i, d, self.ref, [5])
        self.assertEqual(score["distance_queries"], 5)
        self.assertTrue(score["passed"])
        self.ref[2] = {1, 4}
        score = check_features(self.x, i, d, self.ref, [5])
        self.assertEqual(score["holdout_recall"], .75)
        self.assertFalse(score["passed"])

    def test_bad_last_row(self):
        for pair in ([0, 1], [1, 6], [3, 3], [4, 5]):
            self.ids[-1] = pair
            self.assertRaises(ValueError, self.scan)

    def test_bad_distance(self):
        for value in (-1, .8, np.nan, np.inf):
            self.dist[-1, 1] = value
            self.assertRaises(ValueError, self.scan)
        self.dist[-1, 1] = 4
        i, d = self.scan()
        self.assertRaises(ValueError, check_features, self.x, i, d, self.ref, [5])

    def test_simultaneous_peaks(self):
        (self.root / "records").mkdir()
        idle = self.root / "records/idle.csv"
        idle.write_text("A, 12\nB, 18\n")
        m = self.root / "monitor"
        m.mkdir()
        (m / "devices.json").write_text('[["A"],["B"]]')
        trial = dict(width=2, wall_s=100, peak_rss_bytes=2**30)
        stage = dict(samples=300, peak_sampled_RSS_MiB=768, peak_scratch_bytes=2**31,
                     peak_per_GPU_MiB=[4096, 2048], peak_total_GPU_MiB=5120)
        data = dict(exit=0, remaining_contexts=[], stages={"knn-50m": stage})
        (m / "resource-audit.json").write_text(json.dumps(data))
        peaks = resource_totals(self.root, trial)
        self.assertEqual(peaks["total_vram_gib"], 5)
        self.assertEqual(peaks["ram_gib"], .75)
        self.assertEqual(peaks["process_high_water_gib"], 1)
        idle.write_text("B, 18\nA, 12\n")
        self.assertRaises(ValueError, resource_totals, self.root, trial)


if __name__ == "__main__":
    unittest.main()
