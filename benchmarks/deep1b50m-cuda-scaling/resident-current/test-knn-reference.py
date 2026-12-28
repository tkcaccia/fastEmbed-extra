"""Small deterministic tests for the 50M full-reference builder."""
import hashlib
import importlib
import unittest

import numpy as np
import inputs

ref = importlib.import_module("knn-reference")


class ReferenceTest(unittest.TestCase):
    def test_query_identity(self):
        q = ref.queries()
        self.assertEqual((q.shape, q.dtype), ((1152,), np.dtype("<i4")))
        self.assertEqual(len(set(q)), 1152)
        self.assertEqual(hashlib.sha256(q).hexdigest(), ref.QUERY_SHA)
        meta, old = inputs.historical(inputs.asset("input-receipt.json"),
                                      inputs.asset("exact-50m.csv"))
        self.assertEqual((q[:128]+1).tolist(), sorted(old))
        self.assertTrue(set(q+1).isdisjoint(meta["evaluation_rows"]))
        self.assertTrue(np.all(np.diff(q[128:]) > 0))

    def test_ties_and_self_across_blocks(self):
        x = np.zeros((90, 3), dtype="<f4")
        x[50:, 0] = np.arange(1, 41) / 64
        queries = np.array([0, 7, 48, 83, 89])
        observed, sha = ref.reference(x, queries, block=7, batch=2)
        self.assertEqual(sha, hashlib.sha256(x).hexdigest())
        self.assertEqual(observed.dtype, np.dtype("<i4"))
        for q, hits in zip(queries, observed):
            expected = sorted((i for i in range(len(x)) if i != q),
                              key=lambda i: (abs(x[i, 0]-x[q, 0]), i))
            self.assertEqual(list(hits), expected[:30])

    def test_small_random_scan(self):
        rng = np.random.default_rng(42)
        x = (rng.uniform(-0.1, 0.1, (237, 96))).astype("<f4")
        q = np.array([193, 2, 150, 200])
        result, _ = ref.reference(x, q, block=45, batch=3)
        for i, hits in zip(q, result):
            d = ((x.astype(float) - x[i])**2).sum(axis=1)
            d[i] = np.inf
            self.assertEqual(list(hits), list(np.argsort(d)[:30]))

    def test_exact_rerank(self):
        # A tiny positive offset is lost when squared and added to one.
        x = np.zeros((48, 2), dtype="<f4")
        x[1:32, 0] = 1
        x[1, 1] = 2.0**-40
        x[32:, 0] = 1.25
        hits, _ = ref.reference(x, np.array([0]), block=13)
        self.assertEqual(list(hits[0]), list(range(2, 32)))
        x[32:, 0] = 1
        with self.assertRaisesRegex(ValueError, "unresolved boundary"):
            ref.reference(x, np.array([0]))

    def test_norm_bound(self):
        x = np.zeros((41, 2), dtype="<f4")
        x[19, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "norm bound"):
            ref.reference(x, np.array([0]))


if __name__ == "__main__":
    unittest.main()
