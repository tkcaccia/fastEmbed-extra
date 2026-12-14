"""Offline tests for the resident scaling receipt collector."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


collect = load("collect-receipts")
specs = load("make-specs")


class FakeProvider:
    def __init__(self):
        self.jobs = {}
        self.files = {}
        self.logs = {}
        self.fetches = []

    def whoami(self):
        return {"name": collect.ACCOUNT}

    def inspect_job(self, namespace, job_id):
        assert namespace == collect.ACCOUNT
        return self.jobs[job_id]

    def get_bucket_paths_info(self, bucket, paths):
        assert not any(p.endswith((".f32", ".i64", ".tar", "telemetry.csv")) for p in paths)
        for path in paths:
            if (bucket, path) in self.files:
                data = self.files[bucket, path]
                yield SimpleNamespace(path=path, size=len(data), xet_hash=hashlib.sha256(data).hexdigest())

    def download_bucket_files(self, bucket, requests, raise_on_missing_files):
        assert raise_on_missing_files
        for obj, local in requests:
            self.fetches.append(obj.path)
            local.write_bytes(self.files[bucket, obj.path])

    def fetch_job_logs(self, namespace, job_id, tail, follow):
        assert namespace == collect.ACCOUNT and tail <= 256 and not follow
        return iter(self.logs[job_id])


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.api = FakeProvider()
        self.volumes = [dict(source=f"{collect.ACCOUNT}/results", mount_path="/results",
                             read_only=False, type="bucket")]
        self.archive_number = 0

    def plan(self, rows, recovery_files=None):
        self.archive_number += 1
        label = str(self.archive_number)
        locked = {"source-lock.tsv": f"fastEmbedR\t{label}\n".encode(),
                  "SHA256SUMS": b"sample worker digest\n",
                  "input-receipt.json": json.dumps(dict(prefix_sha256="a" * 64)).encode()}
        if recovery_files:
            locked.update(recovery_files)
            locked["SHA256SUMS"] = "".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
                                           for name, raw in recovery_files.items()).encode()
        archive = self.root / f"version-{label}.tar"
        with tarfile.open(archive, "w") as bundle:
            for name, raw in locked.items():
                member = tarfile.TarInfo(name)
                member.size = len(raw)
                bundle.addfile(member, io.BytesIO(raw))
        digest = collect.file_digest(archive)
        directory = self.root / f"jobs-{digest[:12]}"
        directory.mkdir()
        allocations = []
        for row in rows:
            case, spec = specs.spec_for(row, archive.name, digest, "fixture", self.volumes)
            collect.write_json(directory / f"{case}.json", spec)
            allocations.append(dict(case=case, methods=row[-1]))
        budget = dict(archive_sha256=digest, archive=archive.name, allocations=allocations)
        collect.write_json(directory / "budget.json", budget)
        return directory, budget, locked

    def submit(self, plan, case, job_id, stage="COMPLETED", message=None, with_receipts=True):
        directory, budget, locked = plan
        submission = directory / f"{case}-submission.log"
        with submission.open("a") as stream:
            stream.write("launcher diagnostic\n")
            json.dump(dict(job_id=job_id, url=f"https://huggingface.co/jobs/tkcaccia/{job_id}"),
                      stream, indent=2)
            stream.write("\n")
        spec = collect.json_file(directory / f"{case}.json")
        launch = collect.sealed_attempt(self.root, budget, case, spec, job_id)
        now = datetime.now(timezone.utc)
        self.api.jobs[job_id] = SimpleNamespace(
            id=job_id, flavor=spec["flavor"], status=SimpleNamespace(stage=stage, message=message),
            owner=SimpleNamespace(name=collect.ACCOUNT), labels=spec["labels"], command=spec["command"],
            docker_image=spec["image"].removeprefix("docker.io/"),
            volumes=[SimpleNamespace(path=None, **volume) for volume in spec["volumes"]],
            started_at=now, finished_at=now if stage != "RUNNING" else None, durations=None)
        records = dict(protocol=dict(storage="resident", arm=launch.arm, image=spec["image"],
                                     hardware=launch.hardware, gpus=list(range(launch.count)),
                                     requested_gpu_count=launch.count, methods=list(launch.methods),
                                     row_limit=50_000_000, seed=42, k=30),
                       terminal=dict(status="pass", cleanup_verified=True,
                                     cases={"full": {launch.arm: {"knn": "pass"}}}))
        files = {f"{kind}.json": json.dumps(receipt).encode() for kind, receipt in records.items()}
        files.update({"full/input.json": json.dumps(dict(n=50_000_000, input_sha256="a" * 64)).encode(),
                      "full/" + launch.arm + "-knn/recall.json": b'{"mean_recall": 0.993}',
                      "full/" + launch.arm + "-knn/result.json": b'{"rows": 50000000}',
                      "full/" + launch.arm + "-knn/attempt.json": b'{"status": "pass"}',
                      "full/" + launch.arm + "-pca/quality.json": b'{"all_finite": true}',
                      "full/" + launch.arm + "-pca/layout.f32": b"must remain in the bucket"})
        files.update({"source-lock.tsv": locked["source-lock.tsv"], "SHA256SUMS": locked["SHA256SUMS"],
                      "source-input-receipt.json": locked["input-receipt.json"]})
        if with_receipts:
            self.api.files.update({(launch.bucket, f"{launch.prefix}/{name}"): raw
                                   for name, raw in files.items()})
        return launch

    def test_mixed_archives_statuses_and_small_receipts_only(self):
        first = self.plan([("native", "rtx-pro-6000", 1, 70, ["knn", "pca"]),
                           ("nvidia", "h200", 1, 58, ["knn", "tsne"])])
        second = self.plan([("nvidia", "rtx-pro-6000", 1, 75, ["knn", "umap"]),
                            ("native", "rtx-pro-6000", 2, 63, ["knn"]),
                            ("native", "rtx-pro-6000", 4, 58, ["knn"]),
                            ("native", "rtx-pro-6000", 8, 54, ["knn"])])
        native = self.submit(first, "native-rtx-pro-6000-g1", "a" * 24, "ERROR")
        nvidia = self.submit(second, "nvidia-rtx-pro-6000-g1", "b" * 24, "COMPLETED")
        self.submit(first, "nvidia-h200-g1", "c" * 24, "RUNNING")
        self.submit(second, "native-rtx-pro-6000-g2", "d" * 24, "CANCELED", with_receipts=False)
        self.submit(second, "native-rtx-pro-6000-g4", "e" * 24, "ERROR", "Job timed out", False)
        self.submit(second, "native-rtx-pro-6000-g8", "f" * 24, "ERROR", "Startup failure", False)
        out = self.root / "snapshot"
        rows = collect.collect(self.api, self.root, out, {})
        self.assertEqual(sorted(row["collection_state"] for row in rows.values()),
                         ["canceled", "no_artifacts", "pending", "ready", "ready", "timed_out"])
        for attempt in (native, nvidia):
            recorded = collect.json_file(out / attempt.case / "provider.json")
            self.assertTrue(recorded["report_eligible"])
            self.assertEqual(recorded["archive_sha256"], attempt.digest)
            self.assertTrue((out / attempt.case / "full" / f"{attempt.arm}-knn" / "recall.json").is_file())
        self.assertNotEqual(native.digest, nvidia.digest)
        self.assertFalse(any(p.name == "layout.f32" for p in out.rglob("*")))
        self.assertTrue(self.api.fetches)

    def test_retries_select_version_and_keep_both_attempts(self):
        case = "native-rtx-pro-6000-g1"
        first = self.plan([("native", "rtx-pro-6000", 1, 70, ["knn"])])
        second = self.plan([("native", "rtx-pro-6000", 1, 70, ["knn"])])
        self.submit(first, case, "a" * 24, "CANCELED", with_receipts=False)
        winner = self.submit(second, case, "b" * 24)
        ambiguous = self.root / "ambiguous"
        states = collect.collect(self.api, self.root, ambiguous, {})
        self.assertEqual(states[case]["collection_state"], "selection_required")
        explicit = self.root / "explicit"
        states = collect.collect(self.api, self.root, explicit, {case: winner.job_id})
        self.assertEqual(states[case]["collection_state"], "ready")
        self.assertEqual(len(list((explicit / "attempts").iterdir())), 2)
        with self.assertRaises(FileExistsError):
            collect.collect(self.api, self.root, explicit, {case: winner.job_id})

    def test_unbound_archive_and_duplicate_prefix_are_ineligible(self):
        case = "native-rtx-pro-6000-g1"
        plan = self.plan([("native", "rtx-pro-6000", 1, 70, ["knn"])])
        launch = self.submit(plan, case, "a" * 24)
        self.api.files[launch.bucket, f"{launch.prefix}/source-lock.tsv"] = b"some other build"
        states = collect.collect(self.api, self.root, self.root / "unbound", {})
        self.assertEqual(states[case]["collection_state"], "receipt_incomplete_or_unverified")
        self.submit(plan, case, "b" * 24)
        self.api.fetches.clear()
        states = collect.collect(self.api, self.root, self.root / "collision", {case: launch.job_id})
        self.assertEqual(states[case]["collection_state"], "prefix_collision")
        self.assertFalse(self.api.fetches)

    def test_rejects_oversize_receipt_and_mismatched_provider(self):
        case = "native-rtx-pro-6000-g1"
        plan = self.plan([("native", "rtx-pro-6000", 1, 70, ["knn"])])
        launch = self.submit(plan, case, "a" * 24)
        self.api.files[launch.bucket, f"{launch.prefix}/terminal.json"] = b"x" * (collect.MAX_BYTES+1)
        states = collect.collect(self.api, self.root, self.root / "large", {})
        self.assertEqual(states[case]["collection_state"], "receipt_incomplete_or_unverified")
        self.assertFalse(self.api.fetches)
        self.api.jobs[launch.job_id].flavor = "h200"
        states = collect.collect(self.api, self.root, self.root / "bad-provider", {})
        self.assertEqual(states[case]["collection_state"], "provider_identity_unverified")

    def recovery_fixture(self):
        case = "nvidia-rtx-pro-6000-g2"
        files = {name: f"synthetic contract {name}".encode() for name in collect.RECOVERY_CODE}
        rows = list(range(1, 129))
        files["exact-50m.csv"] = ("row,rank,neighbor\n" + "".join(
            f"{row},{rank},{row + rank}\n" for row in rows for rank in range(1, 31))).encode()
        hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
        plan = self.plan([("nvidia", "rtx-pro-6000", 2, 65, ["knn", "umap"])], files)
        launch = self.submit(plan, case, "a" * 24)
        self.api.files.pop((launch.bucket, f"{launch.prefix}/terminal.json"))
        devices = ["GPU-fixture-1", "GPU-fixture-2"]

        def put(name, data):
            self.api.files[launch.bucket, f"{launch.prefix}/{name}"] = (
                data if isinstance(data, bytes) else json.dumps(data).encode())

        put("protocol.json", dict(storage="resident", arm="nvidia", image=launch.spec["image"],
            hardware=launch.hardware, gpus=devices, requested_gpu_count=2,
            methods=list(launch.methods), row_limit=50_000_000, seed=42, k=30))
        put("full/input.json", dict(n=50_000_000, input_sha256="a" * 64, dimensions=96,
            k=30, seed=42, epochs=200, distance="euclidean", init_sha256="b" * 64,
            audit_queries=rows))
        for method, gpus, backend in (
            ("knn", devices, "cuda_cuvs_all_neighbors_nn_descent"),
            ("umap", devices[:1], "cuda_cuml_umap_precomputed_knn"),
        ):
            result = dict(status="pass", stage=method, input_sha256="a" * 64,
                worker_sha256=hashes["nvidia/worker.py"], storage="resident", rows=50_000_000,
                gpu_count=len(gpus), visible_devices=",".join(gpus), fit_seconds=40,
                actual_backend=backend)
            receipt = f"full/nvidia-{method}"
            put(f"{receipt}/attempt.json", dict(status="pass", cleanup_verified=True,
                case=f"nvidia-{method}", scope="fit_call_peak_and_full_worker_peaks",
                process_seconds=100, peak_group_ram_bytes=2**32, sampled_process_vram_sum_mib=8192,
                peak_device_vram_mib={gpu: 4096 for gpu in gpus},
                device_activity_evidence={gpu: "sampled_utilization" for gpu in gpus}))
            if method == "knn":
                result["graph"] = dict(rows=50_000_000, audited_rows=50_000_000, k=30,
                    width=31, gpu_count=2, metric="euclidean", input_sha256="a" * 64,
                    files={name: dict(sha256="c" * 64, identity=[1, 2, length, 3, 4])
                           for name, length in (("nvidia.indices.i64", 12_400_000_000),
                                                ("nvidia.distances.f32", 6_200_000_000))})
                put(f"{receipt}/recall.json", dict(queries=128, reference_rows=50_000_000,
                    k=30, reference_sha256=hashes["exact-50m.csv"], holdout_queries=64,
                    mean_recall=1, min_recall=1, holdout_recall=1))
                put(f"{receipt}/neighbors.csv", files["exact-50m.csv"])
            else:
                result.update(finite_rows=50_000_000, coordinate_bytes=400_000_000,
                    layout_sha256="d" * 64, coordinate_min=[-1, -1], coordinate_max=[1, 1],
                    init_sha256="b" * 64)
            put(f"{receipt}/result.json", result)
        return launch, hashes, put

    def test_successful_exit_recovers_only_the_observed_portion(self):
        launch, hashes, _ = self.recovery_fixture()
        destination = self.root / "recovered"
        with patch.dict(collect.RECOVERY_CODE, hashes):
            index = collect.collect(self.api, self.root, destination, {})
        case = destination / launch.case
        self.assertEqual(index[launch.case]["collection_state"], "ready_recovered")
        proof = collect.json_file(case / "recovered-terminal.json")
        provider = collect.json_file(case / "provider.json")
        self.assertEqual(provider["terminal_evidence"], "provider_exit_recovery")
        self.assertEqual(provider["terminal_receipt"], "recovered-terminal.json")
        self.assertTrue(provider["report_eligible"])
        self.assertFalse((case / "terminal.json").exists())
        self.assertFalse((case / "full/nvidia-umap/quality.json").exists())
        self.assertTrue(proof["cell_evidence"]["knn"]["exact_reference_receipt"])
        layout = proof["cell_evidence"]["umap"]
        self.assertEqual(layout["rows"], 50_000_000)
        self.assertEqual(layout["result_sha256"], collect.file_digest(case / "full/nvidia-umap/result.json"))
        self.assertFalse(layout["quality_scores_retained"])
        self.assertFalse(layout["durable_layout_verified"])

    def test_failed_exit_or_broken_recovery_evidence_stays_unverified(self):
        launch, hashes, put = self.recovery_fixture()
        for kind in ("nonzero_exit", "missing_worker_receipt", "wrong_runner_bytes", "recall_change"):
            with self.subTest(kind=kind), patch.dict(collect.RECOVERY_CODE, hashes), patch.dict(self.api.files):
                job = self.api.jobs[launch.job_id]
                if kind == "nonzero_exit":
                    job.status.stage = "ERROR"
                elif kind == "missing_worker_receipt":
                    self.api.files.pop((launch.bucket, f"{launch.prefix}/full/nvidia-umap/attempt.json"))
                elif kind == "wrong_runner_bytes":
                    collect.RECOVERY_CODE["pair.py"] = "e" * 64
                elif kind == "recall_change":
                    put("full/nvidia-knn/recall.json", dict(mean_recall=.99))
                target = self.root / kind
                try:
                    collect.collect(self.api, self.root, target, {})
                finally:
                    job.status.stage = "COMPLETED"
                self.assertFalse((target / launch.case / "recovered-terminal.json").exists())
                provider = collect.json_file(target / launch.case / "provider.json")
                self.assertFalse(provider["report_eligible"])

    def test_native_log_terminal_recreates_the_exact_bytes(self):
        attempt = SimpleNamespace(arm="native", methods=("knn", "tsne"))
        terminal = dict(status="pass", cleanup_verified=True,
                        cases={"full": {"native": {"knn": "pass", "tsne": "pass"}}},
                        wall_seconds=103.5)
        raw = (json.dumps(terminal, indent=2) + "\n").encode()
        line = dict(record="allocation_terminal", sha256=hashlib.sha256(raw).hexdigest(), **terminal)
        self.assertEqual(collect.native_logged_terminal(json.dumps(line), attempt, "COMPLETED"),
                         (terminal, raw))
        with self.assertRaisesRegex(ValueError, "failed verification"):
            collect.native_logged_terminal(json.dumps(dict(line, wall_seconds=104)), attempt, "COMPLETED")
        with self.assertRaisesRegex(ValueError, "failed verification"):
            collect.native_logged_terminal(json.dumps(line), attempt, "ERROR")

    def test_native_logged_quality_requires_the_retained_full_output_checksum(self):
        result = dict(method="tsne", layout_sha256="b" * 64, early_exaggeration_iter=250,
                      normal_iterations=500, output_audit=dict(rows=50_000_000, dimensions=2,
                          bytes=400_000_000, finite=True, dtype="float32", minimum=[-1, -2], maximum=[3, 4]))
        layout = dict(case="native-tsne", audit="all_row_layout", fit_shape=50_000_000,
                      evaluated_rows=2000, k=30, trustworthiness=.8, preserve_at_30=.4,
                      scope="exact_within_common_evaluation_rows", rows=50_000_000,
                      dimensions=2, bytes=400_000_000, all_finite=True,
                      coordinate_min=[-1, -2], coordinate_max=[3, 4], sha256="b" * 64)
        full = dict(evaluation_rows=list(range(1, 2001)))
        quality = collect.native_layout_quality(json.dumps(layout), result, full)
        self.assertEqual(quality["trustworthiness"], .8)
        self.assertEqual(quality["preserve_at_30"], .4)
        self.assertNotIn("case", quality)
        with self.assertRaisesRegex(ValueError, "checksum"):
            collect.native_layout_quality(json.dumps(dict(layout, sha256="c" * 64)), result, full)

    def test_native_worker_scope_join_preserves_job_ids_and_stays_separate(self):
        old_id, new_id = "a" * 24, "b" * 24
        old, new = (self.root / "attempts" / job_id for job_id in (old_id, new_id))
        for directory, job_id in ((old, old_id), (new, new_id)):
            (directory / "full").mkdir(parents=True)
            gpu = "GPU-" + job_id
            collect.write_json(directory / "protocol.json", dict(
                gpus=[gpu], cpu_ids=list(range(8)), image="same locked image"))
            collect.write_json(directory / "full/input.json", dict.fromkeys(
                ("n", "dimensions", "k", "seed", "input_sha256", "init_sha256", "tsne_init_sha256",
                 "evaluation_rows", "audit_queries", "distance"), "same sealed inputs"))
            (directory / "source-lock.tsv").write_text("same source\n")
            (directory / "source-input-receipt.json").write_text("same input receipt\n")
            (directory / "runtime.sha256").write_text(f"{job_id[0]*64}  runtime.tar\n")
            (directory / "devices.csv").write_text(f"{gpu}, NVIDIA RTX PRO 6000, 97887, 580.100, 12.0\n")
        collect.write_json(old / collect.WORKER_SCOPE_PROOF, dict(
            runtime_sha256="a" * 64, source_lock_sha256=collect.file_digest(old / "source-lock.tsv"),
            knn_graph=dict(indices_sha256="c" * 64, distances_sha256="d" * 64)))
        collect.write_json(new / "provider.json", dict(report_eligible=True, terminal_receipt=collect.LOGGED_TERMINAL))
        collect.write_json(new / collect.LOGGED_TERMINAL, dict(cases={"full": {"native": {"knn": "pass", "umap": "pass"}}}))
        (self.root / collect.NATIVE_RETRY_CASE).mkdir()
        attempts = [SimpleNamespace(job_id=old_id, digest=collect.NATIVE_V2),
                    SimpleNamespace(job_id=new_id, digest=collect.NATIVE_V4)]
        join = collect.ready_worker_join(self.root, new_id, [old_id, new_id], attempts)
        self.assertEqual(set(join), {"pca", "tsne"})
        self.assertTrue(all(record["job_id"] == old_id for record in join.values()))
        proof = collect.json_file(self.root / collect.NATIVE_RETRY_CASE / "worker-scope-join.json")
        self.assertFalse(proof["allocation_cleanup_proof_available_for_donor"])
        self.assertEqual(proof["retry_job_id"], new_id)
        self.assertNotEqual(proof["retry_runtime_sha256"], proof["donor_runtime_sha256"])
        self.assertFalse((old / "terminal.json").exists())
        data = collect.json_file(new / "full/input.json")
        collect.write_json(new / "full/input.json", dict(data, input_sha256="a different input"))
        with self.assertRaisesRegex(ValueError, "does not match the donor"):
            collect.ready_worker_join(self.root, new_id, [old_id, new_id], attempts)

    def test_rtx_tsne_labels_verified_cuda_memory_failure_without_attempt_file(self):
        case = collect.NVIDIA_RTX1_CASE
        code = {name: f"synthetic {name}".encode() for name in collect.RECOVERY_CODE}
        rows = list(range(1, 129))
        code["exact-50m.csv"] = ("row,rank,neighbor\n" + "".join(
            f"{row},{rank},{row + rank}\n" for row in rows for rank in range(1, 31))).encode()
        code["rtx-tsne-scope.json"] = b'{"fixture":"synthetic"}'
        hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in code.items()}
        plan = self.plan([("nvidia", "rtx-pro-6000", 1, 53, ["knn", "tsne"])], code)
        launch = self.submit(plan, case, "f" * 24, "ERROR", message="Job failed with exit code: 1")
        gpu = "GPU-fixture"

        def put(name, data):
            self.api.files[launch.bucket, f"{launch.prefix}/{name}"] = (
                data if isinstance(data, bytes) else json.dumps(data).encode())

        self.api.files.pop((launch.bucket, f"{launch.prefix}/terminal.json"))
        put("protocol.json", dict(storage="resident", arm="nvidia", image=launch.spec["image"],
            hardware=launch.hardware, gpus=[gpu], requested_gpu_count=1, methods=list(launch.methods),
            row_limit=50_000_000, seed=42, k=30))
        put("devices.csv", f"{gpu}, NVIDIA RTX PRO 6000, 97887, 580.100, 12.0\n".encode())
        put("full/input.json", dict(n=50_000_000, input_sha256="a" * 64, audit_queries=rows))
        common = dict(storage="resident", rows=50_000_000, gpu_count=1, k=30, n_features=96,
            epochs=200, input_sha256="a" * 64, worker_sha256=hashes["nvidia/worker.py"], visible_devices=gpu,
            devices=[dict(name="NVIDIA RTX PRO 6000", compute_capability="12.0")])
        graph = dict(rows=50_000_000, audited_rows=50_000_000, k=30, width=31, gpu_count=1,
            metric="euclidean", input_sha256="a" * 64, files={
                name: dict(sha256="b" * 64, identity=[1, 2, size, 3, 4]) for name, size in (
                    ("nvidia.indices.i64", 12_400_000_000), ("nvidia.distances.f32", 6_200_000_000))})
        put("full/nvidia-knn/result.json", dict(common, stage="knn", status="pass", fit_seconds=20,
            actual_backend="cuda_cuvs_all_neighbors_nn_descent", graph=graph))
        put("full/nvidia-knn/attempt.json", dict(status="pass", case="nvidia-knn", cleanup_verified=True,
            peak_group_ram_bytes=2**32, peak_device_vram_mib={gpu: 4096}, sampled_process_vram_sum_mib=4096,
            device_activity_evidence={gpu: "sampled_utilization"}))
        put("full/nvidia-knn/neighbors.csv", code["exact-50m.csv"])
        put("full/nvidia-knn/recall.json", dict(queries=128, reference_rows=50_000_000, k=30,
            reference_sha256=hashes["exact-50m.csv"], holdout_queries=64, mean_recall=1,
            min_recall=1, holdout_recall=1))
        failed = dict(common, stage="tsne", status="failed", error_type="MemoryError",
                      error="cudaErrorMemoryAllocation requesting synthetic GPU buffer")
        put("full/nvidia-tsne/result.json", failed)
        terminal = dict(status="partial", cleanup_verified=True,
                        cases={"full": {"nvidia": {"knn": "pass", "tsne": "failed"}}}, wall_seconds=120)
        raw = (json.dumps(terminal, indent=2) + "\n").encode()
        self.api.logs[launch.job_id] = [json.dumps(dict(
            record="allocation_terminal", sha256=hashlib.sha256(raw).hexdigest(), **terminal))]
        with patch.dict(collect.RECOVERY_CODE, hashes), patch.dict(collect.NVIDIA_RTX_TSNE_DRIVERS, {launch.digest: {}}):
            snapshot = self.root / "rtx-terminal"
            collect.collect(self.api, self.root, snapshot, {})
            proof = collect.json_file(snapshot / case / collect.NVIDIA_RTX_TSNE_PROOF)
            self.assertEqual(proof["status"], "cuda_memory_limit")
            self.assertFalse(proof["tsne"]["timing_available"])
            self.assertFalse(proof["tsne"]["peak_memory_available"])
            self.assertIsNone(proof["tsne"]["attempt_sha256"])
            self.assertEqual((snapshot / case / collect.LOGGED_TERMINAL).read_bytes(), raw)
            put("full/nvidia-tsne/result.json", dict(failed, error="Host allocator exhausted memory"))
            rejected = self.root / "rtx-host-failure"
            collect.collect(self.api, self.root, rejected, {})
            self.assertFalse((rejected / case / collect.NVIDIA_RTX_TSNE_PROOF).exists())

    def test_rtx_tsne_success_uses_logged_quality_and_the_exact_coordinate_extent(self):
        case = self.root / "nvidia-tsne"
        case.mkdir()
        result = dict(layout_sha256="a" * 64, finite_rows=50_000_000, coordinate_bytes=400_000_000,
            coordinate_min=[-62, -61], coordinate_max=[65, 67], early_exaggeration_iter=250,
            normal_iterations=500, reported_iteration=750, actual_backend="cuda_cuml_tsne_fft_precomputed_knn",
            fit_gpu_count=1, graph_build_gpu_count=1,
            controls=dict(method="fft", perplexity=30, n_neighbors=31, random_state=42))
        log = dict(case="nvidia-tsne", audit="all_row_layout", fit_shape=50_000_000,
            rows=50_000_000, dimensions=2, bytes=400_000_000, sha256="a" * 64,
            all_finite=True, evaluated_rows=2000, k=30, scope="exact_within_common_evaluation_rows",
            coordinate_min=[-62, -61], coordinate_max=[65, 67], trustworthiness=.94, preserve_at_30=.6)
        with self.assertRaisesRegex(ValueError, "coordinate bounds differ"):
            collect.nvidia_tsne_retry_layout(case, result, json.dumps(dict(log, coordinate_min=[-72, -61])))
        proof = collect.nvidia_tsne_retry_layout(case, result, json.dumps(log))
        self.assertEqual(proof["quality_receipt"], "logged-quality.json")
        self.assertFalse(proof["durable_layout_verified"])
        retained = collect.json_file(case / "logged-quality.json")
        self.assertEqual(retained["trustworthiness"], .94)
        self.assertEqual(retained["sha256"], result["layout_sha256"])

    def test_rtx_tsne_join_keeps_the_original_three_methods_locked(self):
        original_id, retry_id = "a" * 24, "b" * 24
        original, retry = (self.root / "attempts" / job for job in (original_id, retry_id))
        for directory, gpu in ((original, "GPU-old"), (retry, "GPU-new")):
            (directory / "full").mkdir(parents=True)
            collect.write_json(directory / "protocol.json", dict(gpus=[gpu], image="same",
                                                                 cpu_ids=list(range(8))))
            collect.write_json(directory / "full/input.json", dict.fromkeys(
                ("n", "dimensions", "k", "seed", "epochs", "input_sha256", "init_sha256", "tsne_init_sha256",
                 "evaluation_rows", "audit_queries", "distance"), "same locked input"))
            (directory / "source-lock.tsv").write_text("same source\n")
            (directory / "source-input-receipt.json").write_text("same input receipt\n")
            (directory / "devices.csv").write_text(f"{gpu}, NVIDIA RTX PRO 6000, 97887, 580.100, 12.0\n")
        collect.write_json(original / "provider.json", dict(report_eligible=True, terminal_receipt="terminal.json"))
        collect.write_json(original / "terminal.json", dict(
            cases={"full": {"nvidia": {"knn": "pass", "pca": "pass", "umap": "pass"}}}))
        old = original / "full/nvidia-knn/result.json"
        old.parent.mkdir()
        collect.write_json(old, dict(worker_sha256="a" * 64))
        collect.write_json(retry / collect.NVIDIA_RTX_TSNE_PROOF, dict(
            status="cuda_memory_limit", code_sha256={"nvidia/worker.py": "a" * 64}))
        (self.root / collect.NVIDIA_RTX1_CASE).mkdir()
        retry_digest = next(iter(collect.NVIDIA_RTX_TSNE_DRIVERS))
        attempts = [SimpleNamespace(job_id=original_id, digest=collect.NVIDIA_RTX1_ORIGINAL),
                    SimpleNamespace(job_id=retry_id, digest=retry_digest)]
        joined = collect.ready_nvidia_tsne_join(self.root, original_id, [original_id, retry_id], attempts)
        self.assertEqual(joined["job_id"], retry_id)
        self.assertEqual(joined["status"], "cuda_memory_limit")
        sidecar = collect.json_file(self.root / collect.NVIDIA_RTX1_CASE / "rtx-tsne-join.json")
        self.assertEqual(sidecar["original_job_id"], original_id)
        self.assertEqual(sidecar["retry_job_id"], retry_id)
        (retry / "source-lock.tsv").write_text("different source lock\n")
        with self.assertRaisesRegex(ValueError, "do not share source"):
            collect.ready_nvidia_tsne_join(self.root, original_id, [original_id, retry_id], attempts)


if __name__ == "__main__":
    unittest.main()
