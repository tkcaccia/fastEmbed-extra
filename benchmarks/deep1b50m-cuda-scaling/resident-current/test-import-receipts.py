"""Offline synthetic receipt fixtures for import_receipts.py. No GPU or benchmark matrix access."""
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import import_receipts as reader
from import_receipts import audit, N, K

DATE = "2026-12-23"
START = DATE+"T01:00:00+00:00"
T = datetime.fromisoformat(START).timestamp()


def write(path, data):
    path.write_text(json.dumps(data)+"\n")
    return sha256(path.read_bytes()).hexdigest()


def fixture(root, count):
    """Mirror jsonlite scalar unboxing, worker, publisher and monitor formats."""
    run = root/str(count)
    records = run/"records"
    fit, monitor = records/"fit", records/"monitor"
    fit.mkdir(parents=True)
    monitor.mkdir()
    write(run/"job-status.json", dict(id=f"fixture-{count}", status="COMPLETED",
          flavor="rtx-pro-6000"+(f"x{count}" if count > 1 else ""),
          started=START, finished=DATE+"T01:10:00+00:00"))
    write(records/"publication-status.json", dict(worker_returncode=0, effective_exit=0, missing=[]))
    sources = {k: dict(base_commit="a"*40, sha256="e"*64, modified=True)
               for k in ("faissR","fastEmbedR")}
    cubins = {k: dict(sm_120=2) for k in sources}
    source = write(records/"sources.json", sources)
    code = write(records/"cubins.json", cubins)
    files = {"sources.json":source, "cubins.json":code, "SHA256SUMS":"b"*64,
             "lib/validate-knn.so":"e"*64}
    for package in sources:
        files[f"lib/R/library/{package}/libs/{package}.so"] = "f"*64
    (records/"library.sha256").write_text("".join(f"{v}  {k}\n" for k,v in files.items()))
    build = dict(archive_sha256="a"*64, scope="cpu-built-sm120-no-device-fits",
                 source_lock_sha256=source, sources=sources, cubins=cubins, manifest_sha256="b"*64)
    cards = [[f"GPU-A{i}", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "v", "97887"]
             for i in range(count)]
    write(monitor/"devices.json", cards)
    (records/"cards.csv").write_text("".join(f"{uid}, {name}\n" for uid,name,*_ in cards))
    (records/"cpu-list.txt").write_text("0,1,2,3,4,5,6,7\n")
    (records/"final-contexts.txt").write_text("")
    ids = list(range(count)) if count > 1 else 0
    uuids = [c[0].lower() for c in cards] if count > 1 else cards[0][0].lower()
    write(fit/"execution.json", dict(rows=N, devices=ids, identities=uuids, storage="resident",
                                    cpu_workers=8, seed=42))
    write(fit/"complete.json", dict(rows=N, cards=count, k=K, exported=["tsne","umap"]))
    meta, reference = audit.historical(audit.asset("input-receipt.json"), audit.asset("exact-50m.csv"))
    queries = sorted(reference)
    write(records/"input.json", dict(n=N, dimensions=96, seed=42, k=K, epochs=200,
          index_base=1, distance="euclidean", initialization="package-native",
          input_sha256=audit.PREFIX, exact_sha256=audit.EXACT, receipt_sha256=audit.RECEIPT,
          audit_ids_sha256=audit.QUERY_IDS, evaluation_ids_sha256=audit.EVAL_IDS,
          evaluation_sha256=meta["evaluation_sha256"], evaluation_rows=meta["evaluation_rows"],
          audit_queries=queries, holdout_queries=queries[1::2],
          files={f:[1,2,4*N*96,4,5] for f in audit.STAGED_FILES}))
    recall = audit.recall(reference, reference)
    write(records/"recall.json", dict(**recall, reference_sha256=audit.EXACT, candidate_sha256="d"*64,
                                      audit_ids_sha256=audit.QUERY_IDS, input_sha256=audit.PREFIX))
    write(fit/"knn-audit.json", dict(**recall, query_rows=queries, held_out=[False,True]*64,
                                    per_query_recall=[1]*128))
    times = [json.dumps(build)]
    samples, summaries = [], {}
    for i, op in enumerate(("knn", "tsne", "umap"), 1):
        start = T+100*i
        times.extend([f"BEGIN {op} {start} ", f"END {op} {start+30} "])
        mem = [1024]*count
        mem[0] = 3072
        # A crossing sample must be omitted, and GPU maxima are not simultaneous.
        samples.extend([[start-1,start+.1,99000,[0]*count,[90000]*count],
                        [start+1,start+1.1,1024*i,[30]*count,mem],
                        [start+2,start+2.1,512,[75]*count,mem[::-1]]])
        summaries[op] = dict(samples=2, peak_sampled_RSS_MiB=1024*i, peak_total_GPU_MiB=sum(mem),
                             peak_per_GPU_MiB=list(map(max,zip(mem,mem[::-1]))),
                             mean_per_GPU_percent=[52.5]*count)
        if op == "knn":
            cfg = dict(knn_provider="faissR", target_recall=.99, input_bytes=N*96*4,
                       output_bytes=N*K*8, nn_descent_niter=20, gpu_devices=ids,
                       cagra_settings=dict(builder="nn_descent"),
                       actual_backend="cuda_cuvs_cagra" if count == 1 else "cuda_cuvs_multi_cagra",
                       distribution="sharded" if count > 1 else "single",
                       per_device_work=[N]*count if count > 1 else N,
                       device_reference_rows=[N//count]*count if count > 1 else N,
                       timing_scope="Resident precompute_knn with host output, excluding input loading and audit")
            stages = {"knn":29}
        else:
            cfg = dict(n=N, backend="cuda", nn_engine="supplied",
                       timing_scope=f"Resident {op} from supplied KNN including native initialization and optimization")
            stages = dict(preprocess=.5, supplied_graph_handling=.5, embedding=20)
            if op == "tsne":
                cfg.update(seed=42, perplexity=30, n_neighbors=30, early_exaggeration_iter_actual=250,
                           n_iter_actual=500, max_iter_actual=750, init="pca_rsvd",
                           init_backend="cuda_native_rsvd", optimizer="opentsne_fitsne_fft_grid_native_cuda",
                           probabilities="implicit_uniform_cuda")
                if count > 1:
                    cfg.update(gpu_devices=ids, optimizer="cuda_resident_coordinated_nccl",
                               fft_ownership="coordinator_global_fft", probabilities="implicit_uniform_cuda_shards",
                               per_device_attraction_edges=[K*N//count]*count)
                stages["initialization"] = 4
            else:
                cfg.update(optimizer="cuda_resident_umap_coordinated"+("_nccl" if count > 1 else ""),
                           gpu_devices=ids, init_backend="cuda_wide_csr_diffusion", n_epochs=200,
                           graph_mode="fuzzy", knn_n_neighbors=30, graph_nnz=2*N*K,
                           initialization_reuse_hit=False, initialization_elapsed_sec=5,
                           optimization_elapsed_sec=13, per_device_edge_visits=[2*N*K*200//count]*count,
                           graph_build=dict(membership_rows_solved=N, membership_parameters_reused=True,
                                            device_edges=[2*N*K//count]*count),
                           graph_cache=dict(graph_cache_mode="retained_device_csr"))
            write(fit/(op+"-coordinates.json"), dict(finite_rows=N, minimum=[0,0], maximum=[1,1]))
            write(records/(op+"-quality.json"), dict(method=op, rows=N, k=K, dimensions=2,
                  bytes=N*8, sha256="1"*64, evaluated_rows=2000, finite_rows=N, all_finite=True,
                  coordinate_min=[0,0], coordinate_max=[1,1], initialization="package-native",
                  input_sha256=audit.PREFIX, evaluation_ids_sha256=audit.EVAL_IDS,
                  evaluation_features_sha256=meta["evaluation_sha256"], evaluation_layout_sha256="0"*64,
                  scope="exact_within_common_evaluation_rows",
                  metrics={k:dict(continuity=.9,preservation=.1,trustworthiness=.91)
                           for k in ("10","30","100")}))
        write(fit/(op+".json"), dict(config=cfg, seconds=29, stages=stages,
                                    worker_seconds=30, outside_clock_seconds=1))
    (monitor/"worker.log").write_text("\n".join(times)+"\n")
    (monitor/"samples.jsonl").write_text("".join(json.dumps(row)+"\n" for row in samples))
    write(monitor/"resource-audit.json", dict(exit=0, remaining_contexts=[], stages=summaries))
    return run, source


class Receipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run, self.source = fixture(self.root,4)

    def test_cli(self):
        paths = [self.run]+[fixture(self.root,count)[0] for count in (1,8,2)]
        dest = self.root/"native.csv"
        with patch.object(sys, "argv", ["import_receipts.py", "--source-sha256",self.source,
                          "--run-date", DATE, "--output",str(dest),*map(str,paths)]):
            reader.main()
        with dest.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows),12)
        self.assertEqual(list(rows[0]),list(reader.FIELDS))
        self.assertEqual([r["operation"] for r in rows],["knn","tsne","umap"]*4)
        self.assertEqual([float(r["peak_ram_gib"]) for r in rows],[1,2,3]*4)
        self.assertEqual([float(r["peak_total_vram_gib"]) for r in rows[::3]], [3,4,6,10])
        self.assertEqual({float(r["peak_card_vram_gib"]) for r in rows},{3})
        self.assertEqual({r["time_s"] for r in rows},{"29"})
        self.assertEqual([r["initialization"] for r in rows[:3]],
                         ["none","pca_included","native_included"])

    def test_authorization_and_cohort(self):
        for paths,source,date in [([self.run],"0"*64,DATE),([self.run,self.run],self.source,DATE),
                                  ([self.run],self.source,"2026-12-11")]:
            with self.assertRaises(ValueError):
                reader.collect(paths,source,date)
        other = fixture(self.root,2)[0]
        log = other/"records/monitor/worker.log"
        log.write_text(log.read_text().replace("a"*64,"1"*64))
        with self.assertRaisesRegex(ValueError,"Mixed builds"):
            reader.collect([self.run,other],self.source,DATE)

    def test_archive(self):
        archive = self.run/"observations.tar.gz"
        with tarfile.open(archive,"w:gz") as tar:
            tar.add(self.run/"records",arcname="records")
        (self.run/"sha256").write_text(sha256(archive.read_bytes()).hexdigest()+"  "+archive.name+"\n")
        self.assertEqual(len(reader.collect([self.run],self.source,DATE)),3)
        (self.run/"records/fit/knn.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"archive member"):
            reader.collect([self.run],self.source,DATE)

    def test_fail_closed(self):
        for filename,field,value in [
            ("../job-status","status","ERROR"), ("publication-status","missing",["fit/complete.json"]),
            ("fit/complete","rows",N-1), ("fit/execution","devices",[0,0,1,3]),
            ("fit/execution","identities",["A","B","C","D"]),
            ("fit/execution","cpu_workers",4), ("input","initialization","supplied"),
            ("input","input_sha256","f"*64), ("input","holdout_queries",[]),
            ("fit/knn","config.actual_backend","cpu"), ("fit/knn","config.per_device_work",[1,1,1,1]),
            ("fit/knn-audit","mean_recall",.99),("recall","hits",[30,29]*64),
            ("recall","holdout_recall",.99),("fit/tsne","config.nn_engine","auto"),
            ("fit/tsne","config.init","supplied"), ("fit/tsne","config.init_backend","external"),
            ("fit/tsne","config.max_iter_actual",749), ("fit/tsne","stages.initialization",0),
            ("fit/tsne","config.per_device_attraction_edges",[1,2,3,4]),
            ("fit/tsne","worker_seconds",33), ("fit/umap","config.initialization_reuse_hit",True),
            ("fit/umap","config.n_epochs",199), ("fit/umap","config.per_device_edge_visits",[1,2,3,0]),
            ("fit/umap","config.initialization_elapsed_sec",0), ("fit/umap","config.graph_mode","binary"),
            ("monitor/resource-audit","stages.tsne.peak_sampled_RSS_MiB",1024),
            ("monitor/resource-audit","stages.knn.mean_per_GPU_percent",[100]),
            ("monitor/resource-audit","stages.umap.peak_total_GPU_MiB",8192),
            ("monitor/resource-audit","remaining_contexts",["unowned"]), ("monitor/resource-audit","exit",1),
            ("tsne-quality","all_finite",False), ("umap-quality","finite_rows",N-1),
            ("tsne-quality","metrics.10.preservation",-1), ("fit/umap-coordinates","maximum",[9,9])]:
            with self.subTest(filename=filename,field=field):
                path = self.run/"records"/(filename+".json")
                before = path.read_bytes()
                try:
                    data = node = reader.load(path)
                    *keys,last = field.split(".")
                    for key in keys:
                        node = node[key]
                    node[last] = value
                    write(path,data)
                    with self.assertRaises(ValueError):
                        reader.collect([self.run],self.source,DATE)
                finally:
                    path.write_bytes(before)


if __name__ == "__main__":
    unittest.main()
