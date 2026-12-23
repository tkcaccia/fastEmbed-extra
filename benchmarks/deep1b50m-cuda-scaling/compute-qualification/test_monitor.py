import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import monitor


class ObserverTests(unittest.TestCase):
    def test_short_stages_and_overlapping_peaks(self):
        samples = [(i,i+.1,150+i,[80,40],[100+i,200-i]) for i in range(12)]
        stats = monitor.summarize(
            "BEGIN fit 2\nEND fit 7\nBEGIN short 10.1\nEND short 10.15", samples)
        self.assertEqual(stats["fit"], dict(
            samples=5, peak_sampled_RSS_MiB=156, peak_total_GPU_MiB=300,
            peak_per_GPU_MiB=[106,198], mean_per_GPU_percent=[80,40]))
        self.assertEqual(stats["short"], {"samples": 0})

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.args = SimpleNamespace(
            cards=2, timeout=1, out=Path(folder.name)/"observations",
            command=[sys.executable, "-c", "print('BEGIN fit 1\\nEND fit 2')"])
        def fake_query(kind, fields):
            if kind == "compute-apps":
                return []
            if "driver" in fields:
                return [["a","A","driver","1"],["b","A","driver","1"]]
            return [["a","45","23"],["b","60","21"]]
        query = patch.object(monitor, "query", fake_query)
        query.start()
        self.addCleanup(query.stop)

    def test_occupied_device_rejected_before_launch(self):
        with patch.object(monitor, "contexts", return_value=[["b","42"]]):
            with self.assertRaisesRegex(RuntimeError, "empty compute"):
                monitor.run(self.args)
        self.assertFalse((self.args.out / "worker.log").exists())

    def test_success(self):
        monitor.run(self.args)
        report = json.loads((self.args.out / "resource-audit.json").read_text())
        self.assertEqual(report["exit"], 0)
        self.assertEqual(report["remaining_contexts"], [])
        self.assertEqual(report["stages"]["fit"]["samples"], 0)

    def test_termination_is_audited(self):
        self.args.command[-1] = (
            "import os,signal,time; os.kill(os.getppid(),signal.SIGTERM); time.sleep(60)")
        with self.assertRaises(InterruptedError):
            monitor.run(self.args)
        report = json.loads((self.args.out / "resource-audit.json").read_text())
        self.assertLess(report["exit"], 0)
        self.assertEqual(report["remaining_contexts"], [])

    def test_scratch_scope(self):
        folder = self.args.out.parent/"newfit"
        self.assertEqual(monitor.scratch_bytes(folder), 0)
        folder.mkdir()
        (folder/"sub").mkdir()
        data = folder/"sub"/"data"
        data.write_bytes(b"abc")
        (folder/"external").symlink_to(folder.parent, target_is_directory=True)
        self.assertEqual(monitor.scratch_bytes(folder), data.stat().st_blocks * 512)
        self.args.scratch = folder
        with self.assertRaises(ValueError):
            monitor.run(self.args)
        sample = [[1,1.1,100,[22],[10],2560], [2,2.1,120,[4],[15],1024]]
        s = monitor.summarize("BEGIN fit 0\nEND fit 4", sample)
        self.assertEqual(s["fit"]["peak_scratch_bytes"], 2560)

    def test_timeout_only_signals_own_child(self):
        self.args.command[-1] = "import time; time.sleep(60)"
        with self.assertRaises(TimeoutError):
            monitor.run(self.args)
        report = json.loads((self.args.out / "resource-audit.json").read_text())
        self.assertLess(report["exit"], 0)
        self.assertEqual(report["remaining_contexts"], [])


if __name__ == "__main__":
    unittest.main()
