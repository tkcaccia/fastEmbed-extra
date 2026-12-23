"""Offline contracts for the one-card RAPIDS runner. No CUDA imports or fits."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import rapids as worker


def graph(n):
    ids = (np.arange(n)[:, None] + np.arange(31)) % n
    return ids.astype(np.int64), np.broadcast_to(np.arange(31, dtype=np.float32), ids.shape).copy()


class Fake:
    def __init__(self, fault=None):
        self.fault = fault
        self.actions = []
        self.all_neighbors = SimpleNamespace(AllNeighborsParams=self.configure, build=self.build)
        self.nn_descent = SimpleNamespace(IndexParams=lambda **k: k)

    def configure(self, **opts):
        assert opts == dict(algo="nn_descent", n_clusters=32, overlap_factor=4, metric="euclidean",
                            nn_descent_params=dict(graph_degree=64, intermediate_graph_degree=128,
                                                   max_iterations=20, termination_threshold=.0001,
                                                   metric="euclidean"))
        return opts

    def resources(self, device_ids):
        assert device_ids == [0]
        return SimpleNamespace(sync=lambda: self.actions.append("resources.sync"))

    def synchronize(self):
        self.actions.append("sync")

    def build(self, x, width, params, *, indices, distances, resources):
        self.actions.append("knn")
        assert width == 31 and x.dtype == np.float32
        assert indices.dtype == np.int64 and distances.dtype == np.float32
        assert indices.shape == distances.shape == (len(x), 31)
        indices[:], distances[:] = graph(len(x))
        self.graph = indices, distances
        return self.graph

    def embedding(self, method, x, knn_graph):
        self.actions.append(method)
        assert all(a is b for a, b in zip(knn_graph, self.graph))
        if self.fault == method:
            raise MemoryError("failed to allocate device memory")
        if self.fault == "changed" and method == "umap":
            knn_graph[0][0, 1] = 33
        return x[:, :2].copy()

    def umap(self, **params):
        assert params == dict(n_components=2, n_neighbors=31, metric="euclidean",
                              random_state=42, output_type="numpy", n_epochs=200, init="spectral")
        return SimpleNamespace(n_epochs=200, init="spectral", n_neighbors=31,
            fit_transform=lambda x, *, knn_graph: self.embedding("umap", x, knn_graph))

    def tsne(self, **params):
        assert params["init"] == "pca" and params["method"] == "fft"
        assert params["perplexity"] == 30 and params["n_neighbors"] == 31
        assert params["random_state"] == 42 and params["max_iter"] == 750
        assert params["exaggeration_iter"] == 250 and params["output_type"] == "numpy"
        return SimpleNamespace(n_iter_=600 if self.fault == "short" else 749, init="pca", n_neighbors=31,
            fit_transform=lambda x, *, knn_graph: self.embedding("tsne", x, knn_graph))


class TestRapids(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.records = self.work/"records"
        self.fit = self.records/"fit"
        self.fit.mkdir(parents=True)
        self.x = np.random.default_rng(89).normal(size=(256, 96)).astype("<f4")
        self.rows = list(range(1, 221))
        ids, _ = graph(256)
        self.ref = {q: set(ids[q-1, 1:]+1) for q in (231, 233, 241, 243)}

    def read(self, method):
        return json.loads((self.fit/(method+".json")).read_text())

    def check(self, fault=None):
        api = Fake(fault)
        with redirect_stdout(StringIO()):
            success = worker.run(api, self.x, self.work, self.records, self.rows, self.ref)
        self.assertEqual(success, self.read("complete")["passed"])
        self.assertEqual(api.actions.count("knn"), 1)
        return success, api.actions

    def test_one_build_two_package_initializations(self):
        success, calls = self.check()
        self.assertTrue(success)
        self.assertEqual(calls, ["knn", "resources.sync", "sync", "umap", "sync", "tsne", "sync"])
        self.assertEqual(self.read("knn-audit")["holdout_recall"], 1)
        self.assertEqual(self.read("knn-audit")["holdout_queries"], 2)
        for method in ("tsne", "umap"):
            receipt = self.read(method)
            self.assertFalse(receipt["knn_included"])
            self.assertEqual(receipt["initialization"], "package-native")
            self.assertGreater(receipt["seconds"], 0)
            np.testing.assert_array_equal(np.fromfile(self.work/(method+".f32"),
                                                       "<f4").reshape(-1, 2), self.x[:, :2])
            quality = json.loads((self.records/(method+"-quality.json")).read_text())
            self.assertEqual(quality["finite_rows"], len(self.x))
            self.assertEqual(quality["full_layout"]["queries"], sorted(self.ref))
            self.assertEqual(quality["full_layout"]["total_slots"], 120)
            self.assertEqual(set(quality["metrics"]), {"10", "30", "100"})
        with self.assertRaises(ValueError):
            self.check()

    def test_failed_tsne_keeps_umap(self):
        self.assertFalse(self.check("tsne")[0])
        self.assertEqual(self.read("umap")["status"], "pass")
        result = self.read("tsne")
        self.assertEqual(result["error_type"], "MemoryError")
        self.assertNotIn("seconds", result)
        self.assertIn("attempt_seconds", result)
        self.assertFalse((self.work/"tsne.f32").exists())

    def test_failed_umap_allows_tsne(self):
        self.assertFalse(self.check("umap")[0])
        self.assertEqual(self.read("tsne")["status"], "pass")
        self.assertEqual(self.read("umap")["status"], "failed")

    def test_early_stop_rejected(self):
        self.assertFalse(self.check("short")[0])
        self.assertIn("600", self.read("tsne")["error"])

    def test_mutation_prevents_reuse(self):
        success, calls = self.check("changed")
        self.assertFalse(success)
        self.assertNotIn("tsne", calls)
        self.assertEqual(self.read("tsne")["status"], "skipped")

    def test_recall_miss_preserves_evidence(self):
        self.ref[233] = set(range(40, 70))
        success, calls = self.check()
        self.assertFalse(success)
        self.assertEqual(calls, ["knn", "resources.sync", "sync"])
        self.assertEqual(self.read("knn-audit")["holdout_recall"], .5)
        self.assertEqual(self.read("umap")["status"], "skipped")

    def test_self_normalization_and_rejections(self):
        i, d = graph(41)
        i[0, :2], d[0, 1] = [1, 0], 0
        i[40] = np.arange(31)
        detail = worker.normalize((i, d), len(i), block=7)
        self.assertEqual((detail["self_repositioned"], detail["self_inserted"]), (1, 1))
        np.testing.assert_array_equal(i[:, 0], np.arange(len(i)))
        np.testing.assert_array_equal(i[40, 1:], np.arange(30))
        for corrupt in ("duplicate", "infinite", "unordered", "bounds"):
            ids, dist = graph(41)
            if corrupt == "duplicate":
                ids[-1, 3] = ids[-1, 1]
            if corrupt == "infinite":
                dist[-1, 4] = np.inf
            if corrupt == "unordered":
                dist[-1, 4] = 1
            if corrupt == "bounds":
                ids[-1, 4] = 41
            with self.assertRaises(ValueError):
                worker.normalize((ids, dist), 41, block=7)


if __name__ == "__main__":
    unittest.main()
