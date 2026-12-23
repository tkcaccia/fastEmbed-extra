"""Offline Figure 6 checks. Only tiny generated arrays and archived metadata."""
import json
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
import inputs as audit


def sha(data):
    return hashlib.sha256(data).hexdigest()


class InputTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_historical_ids_and_input_receipts(self):
        records = audit.asset("input-receipt.json")
        exact = audit.asset("exact-50m.csv")
        meta, reference = audit.historical(records, exact)
        self.assertEqual(len(reference), 128)
        self.assertEqual(len(meta["evaluation_rows"]), 2000)
        original = audit.SHARED.parents[1]/"verified-receipts"
        if original.is_dir():
            files = sorted(original.glob("*/full/input.json"))
            self.assertEqual(len(files), 8)
            for path in files:
                data = json.loads(path.read_text())
                self.assertEqual(data["audit_queries"], sorted(reference))
                self.assertEqual(data["evaluation_rows"], meta["evaluation_rows"])
                self.assertEqual(data["input_sha256"], audit.PREFIX)
        changed = self.work/"receipt.json"
        changed.write_bytes(records.read_bytes()+b" ")
        with self.assertRaises(ValueError):
            audit.historical(changed,exact)
        changed.write_bytes(exact.read_bytes()+b" ")
        with self.assertRaises(ValueError):
            audit.historical(records,changed)

    def test_prefix_and_panel(self):
        source = self.work/"base.fbin"
        target = self.work/"input.f32"
        matrix = np.arange(44,dtype="<f4").reshape(11,4)
        data = matrix[:7].tobytes()
        header = struct.pack("<II",11,4)
        source.write_bytes(header+matrix.tobytes())
        audit.stage_prefix(source,target,sha(data),7,4,11)
        self.assertEqual(target.read_bytes(), data)
        first_last = matrix[[0,2,6]]
        metadata = dict(rows=7, dimensions=4, evaluation_rows=[1,3,7],
                        evaluation_sha256=sha(first_last.tobytes()))
        np.testing.assert_array_equal(audit.evaluation_features(target, metadata),first_last)
        with self.assertRaises(ValueError):
            audit.evaluation_features(target,dict(metadata,evaluation_rows=[1,2,7]))
        with self.assertRaises(ValueError):
            audit.stage_prefix(source,self.work/"bad-hash",sha(header+data),7,4,11)
        source.write_bytes(struct.pack("<II",4,11)+matrix.tobytes())
        with self.assertRaises(ValueError):
            audit.stage_prefix(source,self.work/"bad-header",sha(data),7,4,11)
        source.write_bytes(header+data)
        with self.assertRaises(ValueError):
            audit.stage_prefix(source,self.work/"short",sha(data),7,4,11)
        matrix[1,0]=np.inf
        source.write_bytes(header+matrix.tobytes())
        with self.assertRaises(ValueError):
            audit.stage_prefix(source,self.work/"inf",sha(matrix[:7].tobytes()),7,4,11)

    def test_csv_and_holdout(self):
        path = self.work/"test.csv"
        good = "row,rank,neighbor\n4,1,1\n4,2,3\n1,1,2\n1,2,3\n"
        path.write_text(good)
        ref = audit.neighbor_rows(path,n=5,k=2)
        self.assertEqual(ref,{1:{2,3},4:{1,3}})
        result = audit.recall(ref,{1:{2,3},4:{2,3}},n=5,k=2)
        self.assertEqual(result["mean_recall"],.75)
        self.assertEqual(result["holdout_recall"],.5)
        self.assertEqual(result["hits"],[2,1])
        self.assertEqual(result["screen_recall"],1.)
        self.assertFalse(result["passed"])
        for invalid in ("1,2,2","1,2,1","1,2,0","1,1,3","1,2,6","1,3,5","1,2,3.1",""):
            path.write_text(good.replace("1,2,3",invalid))
            with self.assertRaises(ValueError):
                audit.neighbor_rows(path,n=5,k=2)
        with self.assertRaises(ValueError):
            audit.recall(ref,{1:{2,3}},n=5,k=2)

    def test_holdout_threshold_is_strict(self):
        ref = {q: set(range(1,31)) for q in range(101,121)}
        observed = ref.copy()
        # Three misses among 300 held-out neighbors put recall exactly at 0.99.
        observed[102] = set(range(4,34))
        result = audit.recall(ref, observed)
        self.assertGreater(result["mean_recall"], .99)
        self.assertEqual(result["holdout_recall"], .99)
        self.assertFalse(result["passed"])
        observed[102] = set(range(3,33))
        self.assertTrue(audit.recall(ref, observed)["passed"])

    def test_complete_cli_on_small_synthetic_input(self):
        n, d = 256, 3
        x = np.random.default_rng(9).normal(size=(2*n,d)).astype("<f4")
        source, work, records = self.work/"base.fbin", self.work/"work", self.work/"records"
        source.write_bytes(struct.pack("<II",2*n,d) + x.tobytes())
        meta = dict(rows=n, dimensions=d, evaluation_rows=list(range(1,221)),
                    evaluation_sha256=sha(x[:220].tobytes()))
        ref = {q:set(range(1,31)) for q in (231,233,241,243)}
        def invoke(*words):
            with mock.patch("sys.argv", ["inputs.py",*map(str,words)]):
                audit.main()
        with mock.patch.multiple(audit,N=n,D=d,SOURCE_N=n*2,
                                 PREFIX=sha(x[:n].tobytes())), \
             mock.patch.object(audit,"historical",return_value=(meta,ref)):
            invoke("prepare",source,work,records)
            expected_files = {"input.f32", "audit-rows.csv", "evaluation-rows.csv"}
            self.assertEqual({f.name for f in work.iterdir()}, expected_files)
            receipt = json.loads((records/"input.json").read_text())
            self.assertEqual(set(receipt["files"]), expected_files)
            self.assertEqual(receipt["initialization"], "package-native")
            self.assertEqual(receipt["holdout_queries"], [233,243])
            self.assertEqual((work/"input.f32").read_bytes(),x[:n].tobytes())
            self.assertEqual((work/"audit-rows.csv").read_bytes(),audit.row_csv(sorted(ref)))
            pred = work/"predicted.csv"
            pred.write_text("row,rank,neighbor\n" + "".join(
                f"{q},{j},{j}\n" for q in ref for j in range(1,31)))
            invoke("recall",work,records,pred)
            self.assertTrue(json.loads((records/"recall.json").read_text())["passed"])
            layout = work/"tsne.f32"
            layout.write_bytes(x[:n,:2].tobytes())
            invoke("score",work,records,"tsne",layout)
            scores = json.loads((records/"tsne-quality.json").read_text())
            self.assertEqual(scores["initialization"], "package-native")
            self.assertEqual(scores["evaluated_rows"],220)
            self.assertEqual(scores["finite_rows"],n)
            self.assertEqual(set(scores["metrics"]),{"10","30","100"})
            with self.assertRaises(ValueError):
                invoke("prepare",source,work,records)
            marker = records/"input.json"
            marker.write_text(json.dumps(dict(receipt, initialization="supplied")))
            with self.assertRaisesRegex(ValueError,"wrong input receipt"):
                invoke("score",work,records,"umap",layout)
            marker.write_text(json.dumps(receipt))
            (work/"input.f32").chmod(0o600)
            with self.assertRaisesRegex(ValueError,"staged file changed"):
                invoke("score",work,records,"umap",layout)

    def test_layout_checks_outside_the_sample(self):
        y = np.array([[1,1],[2,2],[1,0],[-19,-8],[2,3],[1,1],[4,2]],"<f4")
        path = self.work/"layout"
        path.write_bytes(y.tobytes())
        panel,a = audit.coordinates(path,7,[1,3,5,7],block=3)
        np.testing.assert_array_equal(panel,y[[0,2,4,6]])
        self.assertEqual(a["sha256"],sha(y.tobytes()))
        self.assertEqual(a["minimum_rows"],[4,4])
        self.assertEqual(a["maximum_rows"],[7,5])
        self.assertEqual(a["maximum_radius_row"],4)
        for bad in (np.nan,np.inf,-np.inf):
            y[3,1] = bad
            path.write_bytes(y.tobytes())
            with self.assertRaises(ValueError):
                audit.coordinates(path,7,[1,3,5,7],block=3)
        for payload in (bytes(y.nbytes),bytes(y.nbytes-4),bytes(y.nbytes+4)):
            path.write_bytes(payload)
            with self.assertRaises(ValueError):
                audit.coordinates(path,7,[1,3,5,7],block=3)

    def test_quality(self):
        # Duplicate positions and ties are ordered by ascending original ID.
        x = np.array([[0],[0],[3],[5],[6],[7],[9]],dtype=float)
        y = np.array([[0],[2],[4],[4],[1],[0],[2]],dtype=float)
        def full_ranking(v):
            return [sorted((j for j in range(len(v)) if j != i),
                           key=lambda j: (abs(v[i,0]-v[j,0]), j)) for i in range(len(v))]
        a,b = full_ranking(x),full_ranking(y)
        k=2
        n=len(x)
        def metric(reference, estimate):
            penalty = sum(max(0, reference[i].index(j)+1-k)
                          for i in range(n) for j in estimate[i][:k])
            return 1-2*penalty/(n*k*(2*n-3*k-1))
        result = audit.quality(x,y,[k])["2"]
        self.assertAlmostEqual(result["trustworthiness"],metric(a,b))
        self.assertAlmostEqual(result["continuity"],metric(b,a))
        self.assertAlmostEqual(result["preservation"],
            sum(len(set(a[i][:k]) & set(b[i][:k])) for i in range(n))/(n*k))
        z = np.random.default_rng(123).normal(size=(251,2))
        exact = audit.quality(z,z)
        self.assertEqual(set(exact), {"10","30","100"})
        for metrics in exact.values():
            self.assertTrue(all(v == 1.0 for v in metrics.values()))


if __name__ == "__main__":
    unittest.main()
