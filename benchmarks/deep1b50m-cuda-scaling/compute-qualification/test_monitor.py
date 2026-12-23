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

    def test_timeout_only_signals_own_child(self):
        self.args.command[-1] = "import time; time.sleep(60)"
        with self.assertRaises(TimeoutError):
            monitor.run(self.args)
        report = json.loads((self.args.out / "resource-audit.json").read_text())
        self.assertLess(report["exit"], 0)
        self.assertEqual(report["remaining_contexts"], [])


if __name__ == "__main__":
    unittest.main()
