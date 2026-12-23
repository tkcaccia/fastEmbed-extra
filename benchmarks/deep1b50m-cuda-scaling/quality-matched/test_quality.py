"""CPU-only invariants. No vendor imports or GPU calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import sparse
from quality import check, compare, layout, ranks, retained_inputs, score


class QualityChecks(unittest.TestCase):
    def test_ties_self_and_identity(self):
        x = np.repeat(np.arange(180).reshape(-1, 1), 2, axis=0)
        r, order = ranks(x)
        self.assertTrue(np.array_equal(order[:, -1], np.arange(len(x))))
        self.assertEqual(order[0, 1:3].tolist(), [2, 3])
        for metrics in score((r, order), x).values():
            self.assertEqual(set(metrics.values()), {1.0})

    def test_metric_directions(self):
        rng = np.random.default_rng(99)
        x, y = rng.random((333, 5)), rng.random((333, 2))
        xy, yx = score(ranks(x), y), score(ranks(y), x)
        for k in (10, 30, 100):
            self.assertAlmostEqual(xy[k]["continuity"], yx[k]["trustworthiness"])
            self.assertAlmostEqual(xy[k]["preservation"], yx[k]["preservation"])
            self.assertLess(xy[k]["preservation"], 0.5)

    def test_weight_and_support_difference(self):
        a = sparse.csr_matrix([[0., 1., 0.], [1., 0., 0.], [.5, 0., 0.]])
        b = sparse.csr_matrix([[0., .5, 0.], [1., 0., 1.], [0., 0., 0.]])
        self.assertEqual(compare(check(a, 3), check(b, 3)),
                         dict(shared=2, native_only=1, cuml_only=1, differing_shared=1,
                              shared_mean_abs=.25, shared_max_abs=.5))
        with self.assertRaises(ValueError):
            check(sparse.eye(3).tocsr(), 3)

    def test_input_adapter(self):
        class Wrapper:
            def __init__(self, y):
                self.y = y

            def to_output(self, kind):
                if kind != "numpy":
                    raise ValueError("wrong host conversion")
                return self.y

        class Model:
            _knn_indices = Wrapper(np.array([0, 1, 1, 0]))
            _knn_dists = Wrapper(np.array([[0, 3], [0, 3]]))
            init = np.eye(2)

        class DeviceStub:
            ndarray = type("AcceleratorArray", (), {})

        ids = np.array([[0, 1], [1, 0]])
        d = np.array([[0, 3], [0, 3]])
        audit = retained_inputs(Model(), DeviceStub, ids, d, np.eye(2))
        self.assertEqual(set(audit.values()), {"verified"})
        with self.assertRaises(ValueError):
            retained_inputs(Model(), DeviceStub, ids, d + 1, np.eye(2))

    def test_truncated_nonfinite_collapsed(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "coordinates"
            for data in ([0, 1, 2], [0, 1, 2, np.inf], [0, 1, 0, 2]):
                np.array(data, dtype="<f4").tofile(file)
                with self.assertRaises(ValueError):
                    layout(file, 2)


if __name__ == "__main__":
    unittest.main()
