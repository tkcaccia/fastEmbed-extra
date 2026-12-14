import json
import math
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import panel


def tiny_features():
    values = np.arange(64, dtype=np.float32)
    return np.column_stack([values, -values, np.zeros_like(values)])


def tiny_sample_sha():
    rows = panel.select_rows(64, 32)
    return panel.digest(tiny_features()[np.array(rows) - 1].astype("<f4").tobytes())


def tiny_panel(test):
    return patch.multiple(panel, ROWS=64, DIMENSIONS=3, SAMPLE=32, K=5,
                          FEATURE_SHA256=tiny_sample_sha())(test)


class PanelTest(unittest.TestCase):
    def test_real_sampling_is_stable_and_distinct(self):
        rows = panel.select_rows(1_000_000_000, 2048)
        self.assertEqual(rows, sorted(set(rows)))
        self.assertEqual(len(rows), 2048)
        self.assertGreaterEqual(rows[0], 1)
        self.assertLessEqual(rows[-1], 1_000_000_000)
        self.assertEqual(rows, panel.select_rows(1_000_000_000, 2048))

    def test_exact_metrics_match_independent_rank_calculation(self):
        features = np.array([[0, 0], [0, 0], [1, 0], [2, 0], [1, 2], [3, 2]])
        coords = np.array([[2, 2], [1, 2], [1, 2], [0, 0], [2, 0], [3, 2]])
        k, n = 2, len(features)

        def sorted_rows(data, query):
            return sorted((row for row in range(n) if row != query),
                          key=lambda row: (math.dist(data[query], data[row]), row))

        penalty = hits = 0
        for row in range(n):
            reference = sorted_rows(features, row)
            for member in sorted_rows(coords, row)[:k]:
                rank = reference.index(member) + 1
                penalty += max(rank - k, 0)
                hits += rank <= k
        self.assertEqual(panel.within_sample_metrics(panel.exact_ranks(features), coords, k),
                         dict(trustworthiness_at_2=1 - 2 * penalty / (n * k * (2*n - 3*k - 1)),
                              preservation_at_2=hits / (n * k)))

    def fixture(self, folder):
        features = tiny_features()
        layout = folder / "layout.f32"
        features[:, :2].astype("<f4").tofile(layout)
        raw = layout.read_bytes()
        checksum = panel.digest(raw)
        source = (folder / "vectors.fbin").resolve()
        source.write_bytes(struct.pack("<II", 64, 3) + features.astype("<f4").tobytes())
        panel.prepare(SimpleNamespace(source=source, output=folder / "prep"))
        features_path = folder / "prep/features.f32"
        panel_path = folder / "prep/panel.json"
        evidence = folder / "evidence.json"
        evidence.write_text('{"synthetic_receipt":true}\n')
        good_terminal = dict(
            site="chiamaka", method="tsne", backend="cuda", storage="file-backed",
            status="verified_full_fit", exit_code=0, cleanup="clear",
            completed_iterations=750, completed_epochs=None, rows=64, dimensions=2,
            package_commits={name: "1"*40 for name in ("fastEmbedR", "faissR", "gpuinfo")},
            layout_sha256=checksum, graph_sha256="a"*64, initializer_sha256="b"*64,
            terminal_evidence_sha256=panel.digest(evidence.read_bytes()))
        terminal_path = folder / "terminal.json"
        panel.write_json(terminal_path, good_terminal)
        audit_path = folder / "coordinate-audit.json"
        panel.write_json(audit_path, dict(finite_rows=64, dimensions=2, bytes=len(raw),
                                         sha256=checksum))
        proof_path = folder / "density.json"
        panel.write_json(proof_path, dict(
            status="verified_full_extent", coordinate_sha256=checksum, rows=64, dimensions=2,
            coordinate_bytes=len(raw), points_counted=64, sampling=False,
            terminal_audit_sha256=panel.digest(audit_path.read_bytes()),
            coordinate_file_identity=panel.file_stamp(layout.stat()), method="tsne",
            backend="cuda", storage="file-backed"))
        return SimpleNamespace(
            panel=panel_path, features=features_path, layout=layout, terminal=terminal_path,
            terminal_evidence=evidence, audit=audit_path, coordinate_proof=proof_path,
            output=folder / "sample",
            site="chiamaka", method="tsne")

    @tiny_panel
    def test_extraction_scores_identity_and_refuses_rewritten_layout(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            args = self.fixture(folder)
            panel.extract(args)
            report = folder / "report.json"
            panel.score(SimpleNamespace(panel=args.panel, features=args.features,
                                        samples=[args.output], output=report))
            record = json.loads(report.read_text())
            self.assertEqual(len(record["missing_slots"]), 5)
            self.assertEqual(record["cases"]["chiamaka-tsne"]["trustworthiness_at_5"], 1)
            self.assertEqual(record["cases"]["chiamaka-tsne"]["preservation_at_5"], 1)
            stamp = args.layout.stat()
            os.utime(args.layout, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000))
            args.output = folder / "rewritten"
            with self.assertRaisesRegex(ValueError, "verified identity"):
                panel.extract(args)
            self.assertFalse(args.output.exists())

    @tiny_panel
    def test_refuses_a_prefix_and_wrong_audit(self):
        with tempfile.TemporaryDirectory() as work:
            args = self.fixture(Path(work))
            altered = json.loads(args.terminal.read_text())
            altered["completed_iterations"] = 1
            args.terminal.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "optimizer schedule"):
                panel.extract(args)
            original = json.loads(args.audit.read_text())
            original["description"] = "An independently rewritten receipt"
            args.audit.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "different coordinate audit"):
                panel.extract(args)

    @tiny_panel
    @patch("panel.require_ada_compute")
    def test_ada_resident_recipe_survives_audit_and_scoring(self, _compute_guard):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            args = self.fixture(folder)
            args.site, args.method = "ada", "umap"
            terminal = json.loads(args.terminal.read_text())
            recipe = dict(kind="resident_cpu_spectral", seed=27, iterations=50, basis_columns=8,
                          source_graph_sha256="a"*64, graph_repair_sha256="c"*64)
            terminal.update(site="ada", method="umap", backend="cpu", storage="resident",
                            completed_iterations=None, completed_epochs=200,
                            initializer_sha256=None, initializer_provenance=recipe,
                            graph_repair_sha256="c"*64, runtime_patch_sha256="d"*64)
            proof = json.loads(args.coordinate_proof.read_text())
            proof.update(method="umap", backend="cpu", storage="resident")
            args.coordinate_proof.write_text(json.dumps(proof))
            stale = dict(terminal, initializer_provenance=dict(recipe, graph_repair_sha256="f"*64))
            args.terminal.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, "verified settings or graph"):
                panel.extract(args)
            self.assertFalse(args.output.exists())
            args.terminal.write_text(json.dumps(terminal))
            panel.extract(args)
            report = folder / "report.json"
            panel.score(SimpleNamespace(panel=args.panel, features=args.features,
                                        samples=[args.output], output=report))
            result = json.loads(report.read_text())["cases"]["ada-umap"]
            self.assertIsNone(result["initializer_sha256"])
            self.assertEqual(result["initializer_provenance"], recipe)
            self.assertEqual(result["runtime_patch_sha256"], "d"*64)
            self.assertEqual(result["preservation_at_5"], 1)

    def test_stored_initializer_cannot_bypass_required_digest(self):
        source = dict(site="mac", method="tsne", graph_sha256="a"*64, initializer_sha256=None)
        with self.assertRaisesRegex(ValueError, "Only the Ada resident spectral initializer"):
            panel.verified_input_identity(source)
        source.update(initializer_sha256="b"*64, initializer_provenance={})
        with self.assertRaisesRegex(ValueError, "cannot also have a generation recipe"):
            panel.verified_input_identity(source)

    @patch.dict(os.environ, clear=True)
    def test_ada_off_allocation_fails_before_reading(self):
        with self.assertRaisesRegex(ValueError, "Slurm compute allocation"):
            panel.extract(SimpleNamespace(site="ada"))

    @tiny_panel
    def test_refuses_changed_terminal_evidence(self):
        with tempfile.TemporaryDirectory() as work:
            args = self.fixture(Path(work))
            args.terminal_evidence.write_text('{"synthetic_receipt":false}\n')
            with self.assertRaisesRegex(ValueError, "differs from its terminal provenance"):
                panel.extract(args)

    @tiny_panel
    def test_rebuild_matches_across_filesystems_and_refuses_feature_change(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            args = self.fixture(folder)
            alternative = folder / "acquired.fbin"
            alternative.write_bytes((folder / "vectors.fbin").read_bytes())
            self.assertNotEqual(alternative.stat().st_ino, (folder / "vectors.fbin").stat().st_ino)
            fresh = folder / "fresh"
            panel.prepare(SimpleNamespace(source=alternative, output=fresh))
            self.assertEqual((fresh / "panel.json").read_bytes(), args.panel.read_bytes())
            self.assertEqual((fresh / "features.f32").read_bytes(), args.features.read_bytes())
            self.assertNotIn(str(folder), (fresh / "panel.json").read_text())
            first_row = panel.select_rows(64, 32)[0]
            with alternative.open("r+b") as target:
                target.seek(8 + (first_row - 1) * 12)
                target.write(struct.pack("<f", 8192.0))
            rejected = folder / "rejected"
            with self.assertRaisesRegex(ValueError, "frozen Deep1B sample"):
                panel.prepare(SimpleNamespace(source=alternative, output=rejected))
            self.assertFalse(rejected.exists())

    def test_capture_records_the_independent_reference(self):
        capture = json.loads(Path(__file__).with_name("captured-reference.json").read_text())
        self.assertEqual(capture["feature_sha256"], panel.FEATURE_SHA256)
        self.assertEqual(capture["selection_seed"], panel.SEED.decode())
        self.assertEqual(capture["sampled_rows"], panel.SAMPLE)
        self.assertNotEqual(capture["schema"], panel.PANEL_SCHEMA)

    @patch.dict(os.environ, {"SLURM_JOB_ID": "21", "SLURM_JOB_PARTITION": "ada",
                             "SLURM_JOB_NODELIST": "node1"}, clear=True)
    @patch("panel.socket.gethostname", return_value="login1")
    @patch("panel.subprocess.run", return_value=SimpleNamespace(stdout="node1\n"))
    def test_ada_login_rejected_inside_remote_job_context(self, *_):
        with self.assertRaisesRegex(ValueError, "outside the Ada allocation"):
            panel.extract(SimpleNamespace(site="ada"))


if __name__ == "__main__":
    unittest.main()
