"""Offline Figure 6 ledger checks. Synthetic fits stay in a temporary directory."""
import csv
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import import_rapids as merge
from import_rapids import N, native, rapids, load

helpers = runpy.run_path(str(Path(__file__).with_name("test-import-receipts.py")))
fixture, write = helpers["fixture"], helpers["write"]
OOM = "std::bad_alloc: CUDA error: cudaErrorMemoryAllocation out of memory"


def comparator(root, failed=False, invalid=False):
    bad = failed or invalid
    run, _ = fixture(root/"rapids",1)
    records = run/"records"
    monitor, fit = records/"monitor", records/"fit"
    job = load(run/"job-status.json")
    job.update(status="ERROR" if bad else "COMPLETED", id="new-cuml")
    write(run/"job-status.json", job)
    write(records/"publication-status.json", dict(effective_exit=int(bad), missing=[],
                                                  worker_returncode=int(bad)))
    write(fit/"execution.json", dict(versions=rapids.VERSIONS, cpu_affinity=list(range(8)),
          rows=N, features=96, gpu_count=1, seed=42, k=30, storage="resident",
          device=load(monitor/"devices.json")[0][1], input_sha256=rapids.audit.PREFIX,
          initialization="package-native"))
    write(fit/"complete.json",dict(passed=not bad, stages=dict(knn="pass", umap="failed" if invalid else "pass",
                                      tsne="failed" if failed else "pass")))
    log = (monitor/"worker.log").read_text().splitlines()[1:]
    log = [s.replace("tsne","X").replace("umap","tsne").replace("X","umap") for s in log]
    if invalid:
        reason="nonfinite coordinate in the full layout"
        log.append(f"FAILED umap ValueError('{reason}')")
        (records/"umap-quality.json").unlink()
    if failed:
        log.append(f"FAILED tsne RuntimeError('{OOM}')")
        (records/"tsne-quality.json").unlink()
    (monitor/"worker.log").write_text("\n".join(log)+"\n")
    report = load(monitor/"resource-audit.json")
    steps = report["stages"]
    steps["tsne"], steps["umap"] = steps["umap"],steps["tsne"]
    report["exit"] = int(bad)
    write(monitor/"resource-audit.json",report)
    hashes = ["a"*64,"f"*64]
    write(fit/"knn-audit.json",dict(**load(records/"recall.json"), graph_sha256=hashes, rows=N,
                                    index_base=0, self_position=0, bytes=N*31*12))
    write(fit/"knn.json",dict(method="knn", status="pass", seconds=30, attempt_seconds=30,
          gpu_count=1, implementation="cuVS all_neighbors",
          controls=dict(algo="nn_descent",metric="euclidean",width=31,**rapids.BUILD,**rapids.CLUSTERS),
          timing_scope="Public build with host output and synchronization"))
    for op in ("tsne","umap"):
        receipt = dict(method=op, implementation="cuML", controls=rapids.parameters(op,N),
                       initialization="package-native", knn_included=False, graph_sha256=hashes,
                       host_input_bytes=N*96*4, host_graph_bytes=N*31*12, gpu_count=1,
                       timing_scope="Public constructor and fit_transform through host return and synchronization",
                       attempt_seconds=30)
        if invalid and op == "umap":
            receipt.update(status="failed", error_type="ValueError", error=reason)
        elif failed and op == "tsne":
            receipt.update(status="failed", error_type="RuntimeError", error=OOM)
        else:
            receipt.update(status="pass", seconds=30, host_output_bytes=N*8)
            receipt.update({"reported_iteration":749} if op == "tsne" else {"requested_epochs":200})
        write(fit/(op+".json"),receipt)
    return run


class Merge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_published_controls_and_merger(self):
        paths = [fixture(self.root,n) for n in merge.CARDS]
        rows = native.collect([d for d,_ in paths], paths[0][1], helpers["DATE"])
        path = self.root/"native.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=native.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        run = comparator(self.root)
        result = merge.combine(path,run)
        self.assertEqual(len(result),24)
        self.assertEqual(len({(r["implementation"],int(r["allocation"]),r["operation"])
                              for r in result}),24)
        controls = [r for r in result if r["implementation"] == "nvidia" and r["operation"]=="knn"]
        self.assertEqual([round(float(r["time_s"]),1) for r in controls],[1480.1,1277.3,1187.6,1161.4])
        self.assertEqual({r["source_date"] for r in controls},{"2026-12-11"})
        self.assertEqual(len({r["source_job"] for r in controls}),4)
        self.assertEqual({r["memory_scope"] for r in controls},{"lifetime_process_group_rss"})
        for row in result:
            if row["status"] != "pass":
                self.assertFalse(set(row).intersection(merge.METRICS))
                self.assertEqual(row["status"],"single_gpu_only" if row["operation"]=="umap" else "unsupported")
        path.write_text(path.read_text().replace("pca_included","supplied",1))
        with self.assertRaises(ValueError):
            merge.combine(path,run)
        with patch.object(merge,"ARCHIVE",path), self.assertRaises(ValueError):
            list(merge.controls())

    def test_two_card_cohort_requires_opt_in_and_exact_membership(self):
        paths = [fixture(self.root,n) for n in (1,2,4,8)]
        rows = native.collect([d for d,_ in paths], paths[0][1], helpers["DATE"])
        path = self.root/"native.csv"
        def emit(allocations):
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=native.FIELDS)
                writer.writeheader()
                writer.writerows(r for r in rows if int(r["allocation"]) in allocations)
        run = comparator(self.root,failed=True,invalid=True)
        for bad in ((1,4),(1,),(2,4),(1,2,4,8)):
            emit(bad)
            with self.assertRaises(ValueError):
                merge.combine(path, run, pair=True)
        emit((1,2))
        with self.assertRaises(ValueError):
            merge.combine(path, run)
        result = merge.combine(path, run, pair=True)
        self.assertEqual(len(result),12)
        self.assertEqual({int(r["allocation"]) for r in result},{1,2})
        self.assertEqual(sum(r["status"]=="pass" for r in result),8)
        controls = [r for r in result if r["implementation"] == "nvidia" and r["operation"]=="knn"]
        self.assertEqual([round(float(r["time_s"]),1) for r in controls],[1480.1,1277.3])
        self.assertEqual({r["source_date"] for r in controls},{"2026-12-11"})

    def test_nonfinite_outcome_has_no_plotted_metrics(self):
        run = comparator(self.root,failed=True,invalid=True)
        rows = {r["operation"]:r for r in merge.one_gpu(run)}
        self.assertEqual(rows["umap"]["status"],"nonfinite_layout")
        self.assertEqual(rows["tsne"]["status"],"cuda_capacity")
        for r in rows.values():
            self.assertFalse(set(r).intersection(merge.METRICS))
        report = run/"records/fit/umap.json"
        rejected = load(report)
        rejected["error"] = "unrelated parameter error"
        write(report,rejected)
        with self.assertRaises(ValueError):
            merge.one_gpu(run)

    def test_fresh_one_gpu(self):
        rows = merge.one_gpu(comparator(self.root))
        self.assertEqual({r["operation"] for r in rows},{"umap","tsne"})
        self.assertEqual({r["time_s"] for r in rows},{30})
        self.assertEqual({r["source_job"] for r in rows},{"new-cuml"})
        self.assertEqual({r["memory_scope"] for r in rows},{"stage_worker_rss"})
        self.assertEqual({r["operation"]:r["peak_ram_gib"] for r in rows},{"umap":2,"tsne":3})

    def test_oom_requires_complete_earlier_fits_and_terminal_evidence(self):
        run = comparator(self.root,failed=True)
        result = {r["operation"]:r for r in merge.one_gpu(run)}
        self.assertEqual(result["tsne"]["status"],"cuda_capacity")
        self.assertFalse(set(result["tsne"]).intersection(merge.METRICS))
        self.assertEqual(result["umap"]["status"],"pass")
        for name,field,value in [
                ("../job-status","status","RUNNING"),("publication-status","worker_returncode",137),
                ("monitor/resource-audit","exit",0),("fit/tsne","error","std::bad_alloc"),
                ("fit/tsne","error","host out of memory"),("fit/tsne","error","CUDA illegal access"),
                ("fit/umap","status","failed"),("fit/umap","knn_included",True),
                ("fit/umap","requested_epochs",199),("fit/umap","graph_sha256",["e"*64]*2),
                ("fit/knn","status","failed"),("recall","holdout_recall",.99),
                ("umap-quality","finite_rows",N-1),("fit/tsne","controls",{}),
                ("fit/execution","versions",{}),("fit/complete","passed",True)]:
            with self.subTest(name=name,field=field):
                path = run/"records"/(name+".json")
                before = path.read_bytes()
                try:
                    data = load(path)
                    data[field] = value
                    write(path,data)
                    with self.assertRaises(ValueError):
                        merge.one_gpu(run)
                finally:
                    path.write_bytes(before)
        log = run/"records/monitor/worker.log"
        log.write_text(log.read_text().replace(OOM,"std::bad_alloc"))
        with self.assertRaises(ValueError):
            merge.one_gpu(run)


if __name__ == "__main__":
    unittest.main()
