"""Exercise the replay with synthetic receipts and a disposable copy of the article."""

import csv
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import report

replay = runpy.run_path(str(Path(__file__).with_name("replay-figure4.py")))
BASE = Path(os.environ.get("FIGURE4_BASE_ARTICLE",
    Path(__file__).resolve().parents[1] / "pdf/fastembedr-current/fastEmbedR_JSS.pdf"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def write_report(table, rows):
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def recovered_fixture(run, *, corrupt):
    provider = report.read_json(run / "provider.json")
    terminal = report.read_json(run / "terminal.json")
    provider.update(terminal_receipt="recovered-terminal.json",
                    terminal_evidence="provider_exit_recovery",
                    finished_at="2026-12-11T09:00:00+00:00")
    evidence = {}
    for method in ("knn", "pca", "umap"):
        case = run / "full" / f"nvidia-{method}"
        result_path = case / "result.json"
        result = report.read_json(result_path)
        if method == "knn":
            result["graph"] = dict(audited_rows=50_000_000, rows=50_000_000, k=30)
            proof = dict(row_audit="observed_full_knn_graph", exact_reference_receipt=True)
        else:
            quality_path = case / "quality.json"
            sha = "a" * 64
            result.update(finite_rows=50_000_000, coordinate_bytes=400_000_000, layout_sha256=sha)
            retained = method == "pca"
            if retained:
                quality = report.read_json(quality_path)
                quality.update(dimensions=2, bytes=400_000_000, sha256=sha)
                write_json(quality_path, quality)
            else:
                quality_path.unlink()
            proof = dict(row_audit="observed_worker_full_layout", coordinate_sha256=sha,
                         rows=49_999_999 if corrupt and method == "pca" else 50_000_000,
                         coordinate_bytes=400_000_000, quality_scores_retained=retained,
                         independent_layout_check="required_by_sealed_successful_exit",
                         durable_layout_verified=False)
        write_json(result_path, result)
        evidence[method] = dict(proof, result_sha256=replay["file_hash"](result_path),
                                attempt_sha256=replay["file_hash"](case / "attempt.json"))
    terminal.update(schema="figure4/provider-exit-recovery/1", derived=True, status="pass",
                    cleanup_evidence="required_by_sealed_successful_exit",
                    archive_sha256=provider["archive_sha256"], job_id=provider["job_id"],
                    provider_stage=provider["provider_stage"],
                    provider_finished_at=provider["finished_at"], cell_evidence=evidence)
    write_json(run / "recovered-terminal.json", terminal)
    write_json(run / "provider.json", provider)
    (run / "terminal.json").unlink()


def tsne_retry_fixture(root, original, case, memory_failure):
    job = "e" * 24
    retry = root / "attempts" / job
    cell = retry / "full/nvidia-tsne"
    result_status = "failed" if memory_failure else "pass"
    state = "ERROR" if memory_failure else "COMPLETED"
    status = "cuda_memory_limit" if memory_failure else "pass"
    finished = "2026-12-11T09:00:00+00:00"
    digest, input_sha, worker_sha = "f" * 64, "b" * 64, "c" * 64
    old_provider = report.read_json(original / "provider.json")
    write_json(retry / "provider.json", dict(
        job_id=job, provider_stage=state, archive_sha256=digest,
        provider_terminal=True, artifact_binding_verified=True, finished_at=finished))
    for run in (original, retry):
        write_json(run / "full/input.json", dict(n=50_000_000, input_sha256=input_sha))
        (run / "source-lock.tsv").write_text("synthetic-lock")
    write_json(retry / "logged-terminal.json", dict(cleanup_verified=True,
        cases={"full":{"nvidia":{"knn":"pass", "tsne":result_status}}}))
    (retry / "rtx-tsne-provider-log.jsonl").write_text("synthetic-log")
    result = dict(status=result_status, actual_backend="cuda_cuml_tsne", rows=50_000_000,
        gpu_count=1, fit_gpu_count=1, graph_build_gpu_count=1, storage="resident",
        fit_seconds=777, input_sha256=input_sha, worker_sha256=worker_sha,
        layout_sha256="a"*64)
    if memory_failure:
        result["error"] = "CUDA out of memory in synthetic fixture"
    write_json(cell / "result.json", result)
    proof = dict(schema="figure4/rtx-tsne-proof/1", status=status, archive_sha256=digest,
        job_id=job, provider_stage=state, provider_finished_at=finished,
        code_sha256={"nvidia/worker.py":worker_sha}, cleanup_verified=True,
        input_sha256=input_sha, provider_log_sha256=report.file_digest(retry / "rtx-tsne-provider-log.jsonl"),
        terminal_receipt="logged-terminal.json", terminal_sha256=report.file_digest(retry / "logged-terminal.json"),
        tsne=dict(result_sha256=report.file_digest(cell / "result.json")))
    if memory_failure:
        proof["tsne"].update(failure_reason=result["error"], timing_available=False,
                             peak_memory_available=False)
    else:
        write_json(cell / "attempt.json", dict(status="pass",cleanup_verified=True,
            peak_group_ram_bytes=24*2**30,sampled_process_vram_sum_mib=28*1024,
            peak_device_vram_mib={"gpu0":28*1024},process_seconds=900.0))
        write_json(cell / "quality.json",dict(all_finite=True,rows=50_000_000,
            trustworthiness=.96,preserve_at_30=.85,sha256=result["layout_sha256"]))
        proof["tsne"].update(attempt_sha256=report.file_digest(cell / "attempt.json"),
            quality_receipt="quality.json",quality_receipt_sha256=report.file_digest(cell / "quality.json"))
    proof_path = retry / "rtx-tsne-proof.json"
    write_json(proof_path, proof)
    proof_sha = report.file_digest(proof_path)
    write_json(original / "rtx-tsne-join.json", dict(schema="figure4/rtx-tsne-join/1",
        original_job_id=old_provider["job_id"], original_archive_sha256=old_provider["archive_sha256"],
        retry_job_id=job, retry_archive_sha256=digest, retry_proof_sha256=proof_sha,
        source_lock_sha256=report.file_digest(retry / "source-lock.tsv"), input_sha256=input_sha,
        worker_sha256=worker_sha, gpu_model="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        status=status))
    case["tsne_retry"] = dict(job_id=job, evidence="source_bound_rtx_tsne_retry", status=status,
        receipt=f"attempts/{job}/rtx-tsne-proof.json",receipt_sha256=proof_sha)


def fixture(directory, *, cuda_capacity=True, omit_baseline=False, recovered=False, corrupt=False):
    receipt_root = directory / "synthetic-receipts"
    cases = {}
    for hardware, counts in (("rtx-pro-6000", report.SCALING),):
        for arm in report.LIBRARIES:
            for count in counts:
                label = f"{arm}-{hardware}-g{count}"
                job = f"{len(cases):024x}"
                cases[label] = {"job_id": job}
                run = receipt_root / label
                states = {}
                gpu_ids = [f"GPU-{i}" for i in range(count)]
                terminal_status = "pass"
                write_json(run / "protocol.json", dict(storage="resident", requested_gpu_count=count,
                                                       hardware=hardware, arm=arm, gpus=gpu_ids))
                write_json(run / "provider.json", dict(
                    provider_stage="ERROR" if terminal_status == "partial" else "COMPLETED", report_eligible=True,
                    artifact_binding_verified=True, provider_terminal=True, archive_sha256="0" * 64,
                    job_id=job))
                for method in report.METHODS:
                    if hardware == "rtx-pro-6000" and arm == "nvidia" and method == "tsne":
                        continue
                    output = run / "full" / f"{arm}-{method}"
                    result = dict(rows=50_000_000, storage="resident", gpu_count=count,
                                  actual_backend=f"cuda_{arm}_{method}", fit_seconds=750.0 / count + 11,
                                  stage=method, status="pass")
                    attempt = dict(status="pass", cleanup_verified=True, peak_group_ram_bytes=24 * 2**30,
                                   sampled_process_vram_sum_mib=28 * 1024 * count,
                                   peak_device_vram_mib={"gpu0": 28 * 1024}, process_seconds=900.0)
                    if arm == "nvidia" and method in {"tsne", "umap"}:
                        result.update(fit_gpu_count=1, graph_build_gpu_count=count)
                    if omit_baseline and hardware == "rtx-pro-6000" and method == "pca" and count == 1:
                        result["status"] = "failed"
                        attempt["status"] = "failed"
                    states[method] = result["status"]
                    write_json(output / "result.json", result)
                    write_json(output / "attempt.json", attempt)
                    if method == "knn":
                        write_json(output / "recall.json", dict(reference_rows=50_000_000,
                                                               mean_recall=.996, holdout_recall=.993))
                    else:
                        write_json(output / "quality.json", dict(all_finite=True, rows=50_000_000,
                                                                 trustworthiness=.96, preserve_at_30=.85))
                write_json(run / "terminal.json", dict(status=terminal_status, cleanup_verified=True,
                                                         cases={"full": {arm: states}}))
                if recovered and hardware == "rtx-pro-6000" and arm == "nvidia" and count == 2:
                    recovered_fixture(run, corrupt=corrupt)
    nvidia_one = "nvidia-rtx-pro-6000-g1"
    tsne_retry_fixture(receipt_root, receipt_root / nvidia_one, cases[nvidia_one], cuda_capacity)
    write_json(receipt_root / "collection.json", dict(evidence_class="synthetic", cases=cases,
                                       campaign="figure4-resident-paired-20261211"))
    rows = list(report.rows(receipt_root))
    target = directory / "synthetic-input"
    table = target.with_suffix(".csv")
    write_report(table, rows)
    return receipt_root, table, target.with_suffix(".pdf"), rows


class ReplayTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="fer-replay-figure4-synthetic-test-", dir="/tmp")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_common_log_y_range_and_only_rtx_panels(self):
        import matplotlib.pyplot as plt

        _, _, _, rows = fixture(self.root)
        original = plt.subplots
        panels = []
        def capture(*args, **kwargs):
            figure, axes = original(*args, **kwargs)
            panels.extend(axes)
            return figure, axes
        with patch.object(plt, "subplots", side_effect=capture):
            report.render(rows, self.root / "shared-axis")
        self.assertEqual(len(panels), 4)
        for line in panels:
            self.assertEqual(len(line), 4)
            self.assertEqual({axis.get_yscale() for axis in line}, {"log"})
            self.assertEqual(len({axis.get_ylim() for axis in line}), 1)
        self.assertEqual([axis.get_title() for axis in panels[0]], list(report.TITLES.values()))

    def test_verified_cuda_capacity_failure_keeps_the_rtx_panel(self):
        receipts, table, figure, rows = fixture(self.root)
        report.render(rows, figure.with_suffix(""))
        output = self.root / "SYNTHETIC-article.pdf"
        replay["replay"](BASE, receipts, table, figure, output, synthetic=True)
        with replay["pdf"].open(output) as article:
            page = " ".join(article[12].get_text(sort=True).split())
            self.assertIn("cuML t-SNE reached the device-memory limit", page)
            self.assertIn("SYNTHETIC TEST ONLY", page)
        self.assertEqual(replay["file_hash"](BASE), replay["BASE_SHA256"])

    def test_missing_rtx_baseline_refuses_output(self):
        receipts, table, figure, _ = fixture(self.root, omit_baseline=True)
        output = self.root / "SYNTHETIC-denied.pdf"
        with self.assertRaisesRegex(ValueError, "Missing audited one-card"):
            replay["replay"](BASE, receipts, table, figure, output, synthetic=True)
        self.assertFalse(output.exists())

    def test_ordinary_failure_cannot_replace_the_rtx_pair(self):
        receipts, _, _, _ = fixture(self.root)
        result = receipts / "attempts" / ("e" * 24) / "full/nvidia-tsne/result.json"
        data = json.loads(result.read_text())
        data.update(error_type="RuntimeError", error="synthetic Python adapter failure")
        write_json(result, data)
        with self.assertRaisesRegex(ValueError, "Receipt digest mismatch"):
            list(report.rows(receipts))

    def test_paired_rtx_pass_and_unmarked_fixture_rejection(self):
        receipts, table, _, _ = fixture(self.root, cuda_capacity=False)
        self.assertFalse(replay["read_results"](receipts, table, True)[-1])
        with self.assertRaisesRegex(ValueError, "Synthetic fixtures require"):
            replay["read_results"](receipts, table, False)

    def test_rtx_capacity_limit_keeps_timing_and_memory_blank(self):
        receipts, table, _, rows = fixture(self.root)
        self.assertTrue(replay["read_results"](receipts, table, True)[-1])
        failure = next(row for row in rows if replay["identity"](row) == replay["NVIDIA_TSNE"])
        self.assertEqual(failure["status"], "cuda_capacity")
        self.assertIsNone(failure["time_s"])
        self.assertIsNone(failure["peak_total_vram_gib"])
        retry = receipts / "attempts" / ("e" * 24)
        terminal = report.read_json(retry / "logged-terminal.json")
        write_json(retry / "logged-terminal.json", dict(terminal, cleanup_verified=False))
        with self.assertRaisesRegex(ValueError, "Receipt digest mismatch"):
            list(report.rows(receipts))

    def test_csv_cannot_claim_different_results_from_receipts(self):
        receipts, table, _, _ = fixture(self.root)
        table.write_text(table.read_text().replace("761.0", "321.0", 1))
        with self.assertRaisesRegex(ValueError, "report CSV differs"):
            replay["read_results"](receipts, table, True)

    def test_unrelated_vector_figure_is_not_inserted(self):
        receipts, table, figure, rows = fixture(self.root)
        rows[0]["time_s"] *= 1.3
        report.render(rows, figure.with_suffix(""))
        output = self.root / "SYNTHETIC-denied.pdf"
        with self.assertRaisesRegex(ValueError, "not the vector Figure 4"):
            replay["replay"](BASE, receipts, table, figure, output, synthetic=True)
        self.assertFalse(output.exists())

    def test_recovered_timing_keeps_unavailable_quality_blank(self):
        receipts, table, figure, rows = fixture(self.root, recovered=True)
        accepted = next(row for row in rows if replay["identity"](row) == (
            "rtx-pro-6000", "nvidia", 2, "umap"))
        self.assertEqual(accepted["status"], "pass")
        self.assertGreater(accepted["time_s"], 0)
        self.assertIsNone(accepted["trustworthiness"])
        self.assertIsNone(accepted["preserve_at_30"])
        report.render(rows, figure.with_suffix(""))
        output = self.root / "SYNTHETIC-recovered-article.pdf"
        replay["replay"](BASE, receipts, table, figure, output, synthetic=True)
        with replay["pdf"].open(output) as article:
            caption = " ".join(article[12].get_text(sort=True).split())
            self.assertIn("Some timings were recovered from provider records and all-row audits", caption)
            self.assertIn("Unavailable quality scores are flagged in the replication table", caption)

    def test_recovered_corrupt_row_proof_is_rejected_with_retained_quality(self):
        receipts, table, figure, _ = fixture(self.root, recovered=True, corrupt=True)
        self.assertTrue((receipts / "nvidia-rtx-pro-6000-g2/full/nvidia-pca/quality.json").is_file())
        output = self.root / "SYNTHETIC-denied.pdf"
        with self.assertRaisesRegex(ValueError, "Invalid recovered .* proof"):
            replay["replay"](BASE, receipts, table, figure, output, synthetic=True)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
