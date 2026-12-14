"""Parser and aggregation tests. This module does not render figures."""

import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

from figure_receipts import (aggregate, audited_resources, collect_campaign, effective_workers,
                             expected_cap, matches_backend, native_ram_refusal,
                             uncollected, verify_limit, NATIVE_RAM_ERRORS)


SMOKE_ROOT = os.environ.get("FER_FIG23_SMOKE_ROOT")


def example():
    return list(uncollected("linux"))[:3]


class AggregationTests(unittest.TestCase):
    def test_publication_requires_all_published_site_runner_sources(self):
        report = Path(__file__).resolve().parent
        replay = runpy.run_path(str(report / "replay-workstation-figures.py"))
        verify = replay["verify_runner_source"]
        pins = {path: checksum for checksum, path in (
            line.split() for line in (report.parent / "SHA256SUMS").read_text().splitlines())}
        for site in ("linux", "mac"):
            hashes = {name: pins[f"{site}-a1/{name}"] for name in replay["RUNNER_FILES"]}
            verify(report, site, hashes)
            with self.assertRaisesRegex(ValueError, "differs from published sources"):
                verify(report, site, hashes | {"worker.R": "1" * 64})
            del hashes["plan.py"]
            with self.assertRaisesRegex(ValueError, "differs from published sources"):
                verify(report, site, hashes)

    def test_coverage(self):
        rows = [*uncollected("linux"), *uncollected("mac")]
        cells = list(aggregate(rows))
        self.assertEqual(len(rows), 288)
        self.assertEqual(len(cells), 96)
        self.assertEqual({row["status"] for row in cells}, {"pending"})
        self.assertFalse(any("time_s" in row for row in cells))
        self.assertEqual(expected_cap("linux", "cuda", "file_backed"),
                         {"ram": 16 * (2**30), "vram": 12 * (2**30)})
        self.assertEqual(expected_cap("mac", "metal", "file_backed"), {"ram": 28 * (2**30)})

    def test_three_seeds_and_metric_coverage(self):
        rows = example()
        for row, seconds in zip(rows, (12, 3, 4)):
            row.update(status="pass", time_s=seconds, mac_footprint_gib=None)
        rows[1]["host_gib"] = 2.5
        result, = aggregate(rows)
        self.assertEqual(result["status"], "measured")
        self.assertEqual([result[k] for k in ("time_s", "time_s_min", "time_s_max")], [4, 3, 12])
        self.assertEqual(result["host_gib_n"], 1)
        self.assertNotIn("host_gib", result)

    def test_single_long_needs_both_explicit_skips_and_over_one_hour(self):
        rows = example()
        rows[0].update(status="pass", time_s=3601)
        rows[1]["status"] = "skipped_one_hour_rule"
        partial, = aggregate(rows)
        self.assertEqual(partial["status"], "pending")
        self.assertNotIn("time_s", partial)
        rows[2]["status"] = "skipped_one_hour_rule"
        qualified, = aggregate(rows)
        self.assertEqual((qualified["status"], qualified["time_s"]), ("single_long", 3601))
        rows[0]["time_s"] = 3600
        invalid, = aggregate(rows)
        self.assertEqual(invalid["status"], "invalid_evidence")
        self.assertNotIn("time_s", invalid)

    def test_measured_and_resource_limited_seeds_remain_distinct(self):
        rows = example()
        rows[0].update(status="pass", time_s=120)
        rows[1].update(status="ram_cap", status_group="memory_limit")
        result, = aggregate(rows)
        self.assertEqual((result["status"], result["pass_count"]), ("memory_limit", 1))
        self.assertNotIn("time_s", result)
        self.assertEqual(result["seed_status"], "pass/ram_cap/pending")
        self.assertEqual(result["pending_count"], 1)

    def test_native_admission_retains_the_failed_worker(self):
        rows = example()
        row = rows[0]
        row.update(method="tsne", backend="cpu", storage="resident",
                   workers=8, memory_policy=None, input_payload_sha256="1" * 64,
                   package_source={"fastEmbedR": "d6489386a9123960caca9f3171040eae0b594762"})
        dataset = {"fit_controls": {"dimensions": 2}, "quality_rows": [1]}
        plan = {name: row[name] for name in ("backend", "method", "seed", "rows",
                                            "workers", "input_payload_sha256", "memory_policy")}
        plan.update(route="resident", controls=dataset["fit_controls"], quality_rows=[1])
        terminal = {"status": "worker_failed", "exit": 1, "worker_started": True,
                    "cleanup_verified": True}
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            (case / "fit-plan.json").write_text(json.dumps(plan))
            (case / "fit-terminal.json").write_text(json.dumps(terminal))
            log = case / "fit.log"
            log.write_text(NATIVE_RAM_ERRORS["tsne"] + "\nExecution halted\n")
            proof = native_ram_refusal(case, terminal, dataset, row)
            self.assertEqual(proof["status_group"], "native_ram_limit")
            self.assertIsNone(native_ram_refusal(
                case, terminal, dataset, row | {"storage": "file_backed"}))
            self.assertIsNone(native_ram_refusal(case, terminal, dataset, row | {
                "package_source": {"fastEmbedR": "2" * 40}}))
            with self.assertRaisesRegex(ValueError, "completed worker"):
                native_ram_refusal(case, terminal | {"cleanup_verified": False}, dataset, row)
            log.write_text("Error: CUDA kernel launch failed\nExecution halted\n")
            self.assertIsNone(native_ram_refusal(case, terminal, dataset, row))
        for attempt in rows:
            attempt.update(method=row["method"], backend=row["backend"], storage=row["storage"],
                           status="worker_failed", status_group=proof["status_group"])
        result, = aggregate(rows)
        self.assertEqual(result["status"], "native_ram_limit")
        self.assertEqual(result["seed_status"], "worker_failed/worker_failed/worker_failed")
        self.assertNotIn("time_s", result)

    def test_unified_memory_limit_has_distinct_evidence(self):
        row = {"site": "mac", "backend": "metal", "memory_policy": {"ram": 28 * 2**30}}
        stats = {"process_rss_bytes": 10 * 2**30, "timed_process_rss_bytes": 9 * 2**30,
                 "worker_mac_physical_footprint_bytes": 27 * 2**30}
        metrics = audited_resources(stats, row)
        self.assertEqual((metrics["host_gib"], metrics["mac_footprint_gib"]), (9, 27))
        self.assertIsNone(metrics["cuda_gib"])
        self.assertEqual(metrics["cap_samples"]["unified_footprint"], "observed_within_cap")
        self.assertEqual(audited_resources({**stats, "worker_mac_physical_footprint_bytes": None},
                                           row)["cap_samples"]["unified_footprint"], "unsampled")
        stats["worker_mac_physical_footprint_bytes"] = 29 * 2**30
        with self.assertRaisesRegex(ValueError, "unified_footprint exceeded"):
            audited_resources(stats, row)
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            terminal = {"status": "unified_memory_cap", "cleanup_verified": True,
                        "worker_started": True, "resources": stats}
            (case / "fit-terminal.json").write_text(json.dumps(terminal))
            self.assertEqual(verify_limit(terminal["status"], terminal, case, row), "memory_limit")
            with self.assertRaisesRegex(ValueError, "restricted to Apple"):
                verify_limit(terminal["status"], terminal, case, {**row, "site": "linux"})

    def test_effective_workers_use_native_fields(self):
        fit = {"native_resources": {"effective_cpu_workers": 8},
               "settings": {"n.cores_effective": 8}}
        self.assertEqual(effective_workers(fit), 8)
        fit["settings"]["n.cores_effective"] = 4
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            effective_workers(fit)

    def test_native_backend(self):
        self.assertTrue(matches_backend("native_cuda_umap_coordinated_nccl", "cuda"))
        self.assertTrue(matches_backend({"initialization": "cpu", "optimizer": "native_metal"}, "metal"))
        self.assertFalse(matches_backend({"initialization": "cuda", "optimizer": "native_cpu"}, "cuda"))
        self.assertFalse(matches_backend("native_cpu", "cuda"))
        self.assertFalse(matches_backend(["native_cuda", "native_cpu"], "cuda"))

    def test_cli_coverage_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report"
            command = [sys.executable, str(Path(__file__).with_name("render_figure_2_3.py")),
                       "--output", str(output)]
            result = subprocess.run(command, capture_output=True, check=True, text=True)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["counts"], {"pending": 96})
            self.assertEqual(receipt["figures"], [])
            self.assertEqual({p.name for p in output.iterdir()}, {"attempts.csv", "cells.csv", "coverage.md"})


@unittest.skipUnless(SMOKE_ROOT, "Set FER_FIG23_SMOKE_ROOT for actual smoke receipt replay")
class SmokeReceiptTests(unittest.TestCase):
    def setUp(self):
        smoke = Path(SMOKE_ROOT)
        self.plan = smoke / "smoke-3.json"
        self.root = smoke / "actual-5"
        self.case = Path("n12000/cuda-file_backed-tsne-s42")

    def test_audited_actual_smoke_replay(self):
        attempts = list(collect_campaign("linux", self.plan, self.root, allow_smoke=True))
        self.assertEqual(len(attempts), 8)
        self.assertEqual({r["status"] for r in attempts}, {"pass"})
        self.assertEqual({r["layout_verification"] for r in attempts}, {"locally rehashed"})
        self.assertEqual({r["effective_cpu_workers"] for r in attempts if r["backend"] == "cpu"}, {8})
        with self.assertRaisesRegex(ValueError, "Smoke results"):
            list(aggregate(attempts))
        with self.assertRaisesRegex(ValueError, "smoke scope"):
            list(collect_campaign("linux", self.plan, self.root))

    def replay_test_case(self):
        attempts = collect_campaign("linux", self.plan, self.changed, allow_smoke=True,
                                    receipts_only=self.receipts_only)
        return next(row for row in attempts if row["method"] == "tsne"
                    and row["backend"] == "cuda" and row["storage"] == "file_backed")

    def test_seals_and_receipts_only_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.changed = Path(tmp) / "results"
            shutil.copytree(self.root, self.changed)
            self.receipts_only = False
            layout = self.changed / self.case / "layout.f32"
            layout.unlink()
            self.assertEqual(self.replay_test_case()["status"], "invalid_evidence")
            self.receipts_only = True
            report = self.replay_test_case()
            self.assertEqual((report["status"], report["layout_verification"]), ("pass", "terminal receipt"))
            fit_path = self.changed / self.case / "fit.json"
            fit_path.write_bytes(fit_path.read_bytes() + b" ")
            report = self.replay_test_case()
            self.assertEqual(report["status"], "invalid_evidence")
            self.assertIn("checksum mismatch", report["error"])

    def test_memory_limit_needs_observed_breach_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.changed = Path(tmp) / "results"
            self.receipts_only = False
            shutil.copytree(self.root, self.changed)
            cell = self.changed / self.case
            phase = cell / "fit-terminal.json"
            receipt = json.loads(phase.read_text())
            receipt.update(status="vram_cap", exit=-15)
            receipt["resources"]["timed_cuda_vram_bytes"] = 13 * 2**30
            for path in (phase, cell / "terminal.json"):
                path.write_text(json.dumps(receipt))
            report = self.replay_test_case()
            self.assertEqual((report["status"], report["status_group"]), ("vram_cap", "memory_limit"))
            receipt["cleanup_verified"] = False
            for path in (phase, cell / "terminal.json"):
                path.write_text(json.dumps(receipt))
            self.assertEqual(self.replay_test_case()["status"], "invalid_evidence")

    def test_recall_is_measured_separately_from_new_admissibility_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.changed = Path(tmp) / "results"
            self.receipts_only = False
            shutil.copytree(self.root, self.changed)
            graph = self.changed / self.case.parent / "graph"
            recall_path, audit_path = graph / "recall.json", graph / "graph-audit.json"
            recall = json.loads(recall_path.read_text())
            recall["hits"] = [29] * recall["query_count"]
            recall["mean_recall"] = 29 / 30
            audit = json.loads(audit_path.read_text())
            audit["recall"] = recall
            recall_path.write_text(json.dumps(recall))
            audit_path.write_text(json.dumps(audit))
            terminal_path = self.changed / self.case / "terminal.json"
            terminal = json.loads(terminal_path.read_text())
            terminal["graph_mean_recall"] = 29 / 30
            terminal_path.write_text(json.dumps(terminal))
            self.assertEqual(self.replay_test_case()["status"], "invalid_evidence")
            terminal.update(graph_recall_target=.99, graph_recall_target_met=False)
            terminal_path.write_text(json.dumps(terminal))
            report = self.replay_test_case()
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["graph_mean_recall"], 29 / 30)
            self.assertEqual(report["graph_recall_target"], .99)
            self.assertIs(report["graph_recall_target_met"], False)


if __name__ == "__main__":
    unittest.main()
