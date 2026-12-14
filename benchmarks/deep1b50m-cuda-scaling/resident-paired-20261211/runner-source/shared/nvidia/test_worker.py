import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

import worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.output = self.root / "test-output"
        self.output.mkdir()
        self.n = 100

    def tearDown(self):
        self.tmp.cleanup()

    def fixture_graph(self):
        rows = np.arange(self.n, dtype=np.int64)
        ids = (rows[:, None] + np.arange(worker.WIDTH)) % self.n
        distances = np.tile(np.arange(worker.WIDTH, dtype=np.float32), (self.n, 1))
        return ids, distances

    def test_graph_export_checks_all_rows_and_publishes_one_based_fixed_queries(self):
        ix, ds = self.fixture_graph()
        files, info = worker.graph_export(None, ix, ds, self.n, self.work,
                                          self.output, [100, 2], False)
        paths = worker.graph_paths(self.work)
        self.assertEqual(info, dict(normalized_existing_self=0, inserted_missing_self=0))
        for path in paths:
            self.assertEqual(files[path.name]["sha256"], worker.sha256(path))
            worker.check_identity(path, files[path.name]["identity"], files[path.name]["sha256"])
        rows = list(csv.DictReader((self.output / "neighbors.csv").read_text().splitlines()))
        self.assertEqual(len(rows), 60)
        self.assertEqual(rows[0], {"row": "2", "rank": "1", "neighbor": "3"})
        self.assertEqual(rows[30], {"row": "100", "rank": "1", "neighbor": "1"})
        np.testing.assert_array_equal(worker.mapped(paths[0], self.n, 31, "<i8"), ix)

    def test_normalizes_only_missing_or_displaced_self(self):
        ix, ds = self.fixture_graph()
        ix[0] = np.arange(1, 32)
        ix[1, :2] = [2, 1]
        ds[1, 1] = 0
        normalized, distances, moved, added = worker.normalize_neighborhood(ix, ds, 0, self.n)
        self.assertEqual((moved, added), (1, 1))
        np.testing.assert_array_equal(normalized[0, :], np.arange(31))
        self.assertEqual(normalized[1, :2].tolist(), [1, 2])
        self.assertEqual(distances[1, 1], ds[1, 0])
        np.testing.assert_array_equal(distances[0, 1:], ds[0, :30])
        np.testing.assert_array_equal(normalized[2:], ix[2:])

    def test_check_rejects_mutated_graph_file_even_at_same_extent(self):
        path = self.root / "graph.bin"
        path.write_bytes(b"one")
        os.utime(path, ns=(path.stat().st_atime_ns, 0))
        info = path.stat()
        identity = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
        digest = worker.sha256(path)
        path.write_bytes(b"two")
        with self.assertRaisesRegex(ValueError, "Validated local file changed"):
            worker.check_identity(path, identity, digest)

    def test_fuzzy_graph_audit_accepts_inferred_coo_extent(self):
        coo = sparse.coo_matrix(([0.5, 0.5], ([0, 1], [1, 0])))
        audit = worker.check_fuzzy_graph(coo, 3)
        self.assertEqual(audit["observed_coo_shape"], [2, 2])
        self.assertEqual(audit["rows"], 3)
        self.assertEqual(audit["directed_edges"], 2)
        with self.assertRaisesRegex(ValueError, "Invalid public"):
            worker.check_fuzzy_graph(coo, 1)

    def test_graph_export_rejects_duplicate_neighbors(self):
        ix, ds = self.fixture_graph()
        ix[-1, -1] = ix[-1, -2]
        with self.assertRaisesRegex(ValueError, "Repeated neighbor"):
            worker.graph_export(None, ix, ds, self.n, self.work,
                                self.output, [1], False)
        self.assertTrue(all(not path.exists() for path in worker.graph_paths(self.work)))

    def test_layout_complete_receipt(self):
        xy = np.arange(2 * self.n, dtype=np.float32).reshape(self.n, 2)
        class CopyToHost:
            asnumpy = np.asarray
        out = worker.write_layout(CopyToHost, xy, self.n, self.output)
        path = Path(out["layout_path"])
        self.assertEqual(out["finite_rows"], self.n)
        self.assertEqual(path.stat().st_size, 800)
        self.assertEqual(out["layout_sha256"], worker.sha256(path))

    def test_active_stamp_is_cleaned_after_fit_error(self):
        with self.assertRaises(RuntimeError):
            with worker.active(self.output, "cuvs_all_neighbors"):
                self.assertTrue((self.output / "call.active").exists())
                raise RuntimeError("fixture")
        self.assertFalse((self.output / "call.active").exists())

    def test_plan_aliases_and_failure_receipt(self):
        run = self.root / "plan.json"
        run.write_text(json.dumps(dict(method="knn", n=self.n, dimensions=96,
                                       epochs=8, case="test-output", audit_rows=[2])))
        with patch.object(worker, "runtime", side_effect=RuntimeError("fixture CUDA unavailable")):
            with self.assertRaisesRegex(RuntimeError, "fixture CUDA"):
                worker.execute(run)
        receipt = json.loads((self.output / "result.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["stage"], "knn")


if __name__ == "__main__":
    unittest.main()
