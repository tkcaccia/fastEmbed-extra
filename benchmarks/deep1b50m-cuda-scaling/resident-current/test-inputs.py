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

    def test_preflight_after_copy(self):
        n, d = 8, 3
        x = np.arange(n*d, dtype="<f4").reshape(n, d)
        meta = dict(rows=n, dimensions=d, evaluation_rows=[1, 3, 5],
                    evaluation_sha256=sha(x[[0, 2, 4]].tobytes()))
        ref = {6: {1}, 7: {2}}
        records = self.work/"host1"
        copied = self.work/"copy"
        copied.mkdir()
        original = {"input.f32": x.tobytes(),
                    "audit-rows.csv": audit.row_csv(sorted(ref)),
                    "evaluation-rows.csv": audit.row_csv(meta["evaluation_rows"])}
        for name, contents in original.items():
            (self.work/name).write_bytes(contents)
            (copied/name).write_bytes(contents)

        def preflight(work, dest):
            argv = ["inputs.py", "preflight", str(work), str(dest)]
            with mock.patch("sys.argv", argv):
                audit.main()

        with mock.patch.multiple(audit, N=n, D=d, PREFIX=sha(x.tobytes())), \
             mock.patch.object(audit, "historical", return_value=(meta, ref)):
            preflight(self.work, records)
            receipt = (records/"input.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "staged file changed"):
                preflight(copied, records)
            self.assertEqual((records/"input.json").read_bytes(), receipt)

            local = self.work/"host2"
            for name, contents in original.items():
                # Corrupt a feature outside the evaluation panel or a panel ID.
                (copied/name).write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch|changed panel IDs"):
                    preflight(copied, local)
                self.assertFalse((local/"input.json").exists())
                (copied/name).write_bytes(contents)

            def replace_file(path, meta):
                other = self.work/"new.f32"
                other.write_bytes(x.tobytes())
                other.replace(path)

            with mock.patch.object(audit, "evaluation_features", side_effect=replace_file):
                with self.assertRaisesRegex(ValueError, "staged file changed"):
                    preflight(copied, local)
            self.assertFalse((local/"input.json").exists())
            preflight(copied, local)
            check = json.loads((local/"input.json").read_text())
            self.assertIsNone(check["input_stage_seconds"])
            self.assertNotEqual(check["files"], json.loads(receipt)["files"])
            preflight(copied, local)
            audit.verify(copied, local, meta, ref)
            (copied/"input.f32").write_bytes(x.tobytes()[:-1])
            with self.assertRaisesRegex(ValueError, "staged file changed"):
                audit.verify(copied, local, meta, ref)
            with self.assertRaisesRegex(ValueError, "staged feature length"):
                preflight(copied, self.work/"short")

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
            self.assertEqual(scores["full_layout"]["queries"], sorted(ref))
            self.assertEqual(scores["full_layout"]["total_slots"], 120)
            self.assertEqual(scores["full_layout"]["layout_sha256"], sha(layout.read_bytes()))
            self.assertEqual(set(scores["metrics"]),{"10","30","100"})
            self.assertNotIn("saved_graph",scores)
            # Pick different reference IDs from the exact and within-panel checks.
            graph = self.work/"knn.indices.u32"
            graph_ids = (np.arange(n)[:,None] + np.arange(1,31)) % n + 1
            graph_ids.astype("<u4").tofile(graph)
            stamp = dict(method="tsne", n=n, k=30, feature_sha256=audit.PREFIX,
                         graph=dict(ids_sha256=sha(graph.read_bytes())),
                         layout=dict(sha256=scores["sha256"]))
            (work/"fit.json").write_text(json.dumps(stamp))
            out = records/"with-graph.json"
            invoke("score",work,records,"tsne",layout,"--saved-graph-ids",graph,
                   "--output",out)
            extra = json.loads(out.read_bytes())
            saved = extra.pop("saved_graph")
            self.assertEqual(extra, scores)
            self.assertEqual(saved["reference_sha256"],stamp["graph"]["ids_sha256"])
            self.assertNotIn("holdout_hits",saved)
            self.assertEqual(saved["total_slots"],220*30)
            y = x[:n,:2].astype(float)
            d = ((y[:,None,:]-y[None,:,:])**2).sum(axis=2)
            np.fill_diagonal(d,np.inf)
            nearest = np.argsort(d,axis=1,kind="stable")[:220,:30]+1
            hits = [len(set(a)&set(b)) for a,b in zip(nearest,graph_ids)]
            self.assertEqual(saved["hits"],hits)
            self.assertEqual(saved["total_hits"],sum(hits))
            self.assertEqual(saved["queries"],meta["evaluation_rows"])
            with self.assertRaisesRegex(ValueError,"fit and scored layout differ"):
                invoke("score",work,records,"umap",layout,"--saved-graph-ids",graph)
            graph_ids[-1,0] = 0  # Even corruption outside the panel must be detected.
            graph_ids.astype("<u4").tofile(graph)
            with self.assertRaisesRegex(ValueError,"saved graph checksum"):
                invoke("score",work,records,"tsne",layout,"--saved-graph-ids",graph)
            graph_ids[0,0] = 1
            graph_ids.astype("<u4").tofile(graph)
            stamp["graph"]["ids_sha256"] = sha(graph.read_bytes())
            (work/"fit.json").write_text(json.dumps(stamp))
            with self.assertRaisesRegex(ValueError,"invalid saved graph neighbor"):
                invoke("score",work,records,"tsne",layout,"--saved-graph-ids",graph)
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

    def test_full_layout_ties_and_blocks(self):
        path = self.work/"test.f32"
        rng = np.random.default_rng(73)
        for points in (rng.normal(size=(127,2)), rng.integers(-2,3,size=(127,2)),
                       np.zeros((127,2)), 1.e30*rng.normal(size=(127,2))):
            points.astype("<f4").tofile(path)
            x = np.fromfile(path, "<f4").reshape(-1, 2).astype(float)
            digest = sha(path.read_bytes())
            ref, ties = {}, []
            for q in (1, 2, 9, 21, 22, 126, 127):
                diff = x - x[q-1]
                dist = diff[:,0]**2 + diff[:,1]**2
                dist[q-1] = np.inf
                ix = np.argsort(dist, kind="stable")
                ref[q] = set(ix[:5]+1)
                ties.append(bool(dist[ix[4]] == dist[ix[5]]))
            for block in (1, 3, 21, 126, 127, 135):
                got = audit.full_overlap(path, len(x), ref, digest, k=5, block=block)
                self.assertEqual(got["total_hits"], 35)
                self.assertEqual(got["holdout_hits"], 15)
                self.assertEqual(got["cutoff_ties"], ties)
                self.assertEqual(got["queries_with_hits"], 7)
                for q, ids in zip(got["queries"], got["neighbors"]):
                    self.assertNotIn(q, ids)
                    self.assertEqual(set(ids), ref[q])
            with self.assertRaisesRegex(ValueError, "checksum"):
                audit.full_overlap(path, len(x), ref, "0"*64, k=5)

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
