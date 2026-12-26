"""No GPU, provider access or user data required."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

from import_receipts import check_repair
from workspace_usage import audit, summarize


class WorkspaceTests(unittest.TestCase):
    def test_scope(self):
        data = [(0.5, 1.1, 1000, 1, 1), (1.5, 2, 4, 5, 6),
                (2, 2.9, 1, 7, 8), (2.99, 3.1, 1, 1, 1000)]
        result = summarize(data, {"umap": (1, 3)})["umap"]
        self.assertEqual(result, dict(samples=2, peak_temp_bytes=4,
                         peak_staged_input_and_work_bytes=15, peak_temp_and_staged_bytes=16))
        for value in ([], data[::-1], data[:2], data + [(4, 4, -1, 1, 1)],
                      data + [(4, 4, True, 1, 1)], data + [(4, float("nan"), 1, 1, 1)]):
            with self.assertRaises(ValueError):
                summarize(value, {"umap": (1, 3)})

    def test_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            self.assertIsNone(audit(r, ["knn"]))
            (r/"monitor").mkdir()
            (r/"fit-ssd.jsonl").write_text("[1.1,1.2,1,1,1]\n[1.4,1.5,1,1,0]\n")
            (r/"monitor/worker.log").write_text("BEGIN knn 1\nEND knn 2\n")
            self.assertEqual(audit(r, ["knn"])["knn"]["samples"], 2)
            with self.assertRaises(ValueError):
                audit(r, ["umap"])

    def test_sampler(self):
        script = Path(__file__).with_name("trace-io.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            (r/"records").mkdir()
            p = subprocess.run([sys.executable, "-IB", script, "bash", "-c",
                'mkdir -p work/one/two "$TMPDIR"/nested; ln -s .. work/one/loop; '
                'echo x >work/one/two/a; echo y >"$TMPDIR"/nested/b; sleep 1.1; exit 23'],
                cwd=tmp, timeout=10)
            self.assertEqual(p.returncode, 23)
            lines = (r/"records/fit-ssd.jsonl").read_text().splitlines()
            self.assertGreaterEqual(len(lines), 2)
            _, _, temp, work, staged = json.loads(lines[-1])
            self.assertTrue(temp > 0 and work > 0 and staged == 0)

    def test_repairs(self):
        controls = {}
        repair = dict(slots=2, changed_rows=10, groups=2, scanned_zero_rows=10,
                      search_passes=1, search_backend="cpu_exact")
        check_repair(controls, "tsne", repair)
        check_repair(controls, "umap", dict(repair, slots=1))
        check_repair(controls, "tsne", repair.copy())
        for changed in (None, {}, dict(repair, slots=1), dict(repair, groups=False)):
            with self.assertRaises(ValueError):
                check_repair(controls, "tsne", changed)


if __name__ == "__main__":
    unittest.main()
