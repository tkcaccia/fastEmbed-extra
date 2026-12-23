"""CPU-only checks of the monitor and receipt pairing. No benchmark timings."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from verify import audit, verify_input


class TestAudit(unittest.TestCase):
    def save(self, name, value):
        (self.tmp / (name + ".json")).write_text(json.dumps(value))

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.save("input", {"n": 1000000, "features": 96, "neighbors": 30,
                  "gpus": 4, "queries_per_split": 128, "query_seed": 4771})
        self.save("planner-input", {"query_ids": list(range(1, 257)), "target": 0.99,
                  "width": 4, "queue": 384, "nn_descent_niter": 20,
                  "cards": list(range(4)), "repeats": 1})
        self.save("devices", [[str(i), "NVIDIA RTX PRO 6000 Blackwell"]
                              for i in range(4)])
        summary = {"runs_per_mode": 1, "recall_above_target": True, "fits": {}}
        self.monitor = {"exit": 0, "remaining_contexts": [], "stages": {}}
        for mode in ("auto", "sharded", "replicated", "hybrid"):
            selected = "sharded" if mode == "auto" else mode
            label = f"planner-{mode}-4-r1"
            summary["fits"][label] = {"selected": selected, "seconds": 1,
                                      "screen": 1, "holdout": 1}
            self.save(label, {"case": label, "request": mode, "devices": list(range(4)),
                      "distribution": selected, "distribution_plan":
                      {"requested": mode, "selected": selected}, "seconds": 1,
                      "recall": {"screen": 1, "holdout": 1}, "recall_above_target": True})
            self.monitor["stages"][label] = {"samples": 4, "peak_sampled_RSS_MiB": 1000,
                "peak_total_GPU_MiB": 3700, "peak_per_GPU_MiB": [1000] * 4}
        self.save("planner-complete", summary)
        self.save("resource-audit", self.monitor)

    def check(self):
        return audit(self.tmp, self.tmp, 1000000)

    def test_complete(self):
        cases = self.check()
        self.assertEqual(len(cases), 4)
        self.assertIsNone(cases[0]["mean_activity_percent"])

    def test_no_coverage(self):
        self.monitor["stages"]["planner-sharded-4-r1"]["samples"] = 0
        self.save("resource-audit", self.monitor)
        with self.assertRaises(ValueError):
            self.check()

    def test_retained_contexts(self):
        self.monitor["remaining_contexts"] = [["GPU-0", 1]]
        self.save("resource-audit", self.monitor)
        with self.assertRaises(ValueError):
            self.check()

    def test_failed_control(self):
        self.save("planner-failure-replicated-r1", {"error": "failure"})
        with self.assertRaises(ValueError):
            self.check()

    def test_threshold_is_strict(self):
        path = self.tmp / "planner-auto-4-r1.json"
        case = json.loads(path.read_text())
        case["recall"]["holdout"] = 0.99
        self.save("planner-auto-4-r1", case)
        with self.assertRaises(ValueError):
            self.check()

    def test_incomplete_input(self):
        p = self.tmp / "short.fbin"
        p.write_bytes(struct.pack("<ii", 1000000, 96) + b"\x00" * 8)
        with self.assertRaisesRegex(ValueError, "Short fbin"):
            verify_input(p, 1000000)


if __name__ == "__main__":
    unittest.main()
