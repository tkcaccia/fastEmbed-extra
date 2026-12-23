"""Offline publication regression checks using synthetic files only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import publish_worker as pub


class PublishTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.work = Path(d.name)
        self.out = self.work / "remote"

    def worker(self, body):
        return subprocess.run([
            sys.executable, "-B", pub.__file__, str(self.out),
            "--require", "metrics/complete.json", "--require", "metrics/warm-complete.json",
            "--", "bash", "-euo", "pipefail", "-c",
            "mkdir records/metrics; echo simulated > records/worker.log; " + body
        ], cwd=self.work, capture_output=True, text=True, timeout=10)

    def inspect(self, result):
        self.assertNotIn("pop_var_context", result.stderr)
        file = self.out / pub.ARCHIVE
        line = f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {pub.ARCHIVE}\n"
        self.assertEqual((self.out / "sha256").read_text(), line)
        self.assertIn(line, result.stdout)
        with tarfile.open(file) as tar:
            self.assertTrue(all(m.isfile() or m.isdir() for m in tar.getmembers()))
            self.assertEqual(tar.extractfile("records/worker.log").read(), b"simulated\n")
            return json.load(tar.extractfile("records/publication-status.json"))

    def test_success(self):
        result = self.worker("echo '{}' > records/metrics/complete.json; "
                             "echo '{}' > records/metrics/warm-complete.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.inspect(result), dict(worker_returncode=0,
                                                   missing=[], effective_exit=0))

    def test_failed_worker_keeps_diagnostics_and_status(self):
        result = self.worker("exit 23")
        self.assertEqual(result.returncode, 23)
        self.assertEqual(self.inspect(result)["worker_returncode"], 23)

    def test_missing_result_is_failure_even_when_worker_returns_zero(self):
        result = self.worker("touch records/metrics/complete.json")
        self.assertEqual(result.returncode, 65)
        record = self.inspect(result)
        self.assertEqual(record["worker_returncode"], 0)
        self.assertEqual(len(record["missing"]), 2)

    def test_signal(self):
        result = self.worker("kill -TERM $$")
        self.assertEqual(result.returncode, 143)
        self.assertEqual(self.inspect(result)["worker_returncode"], -15)

    def test_existing_destination_prevents_execution(self):
        self.out.mkdir()
        result = self.worker("exit 0")
        self.assertEqual(result.returncode, 74)
        self.assertFalse((self.work / "records").exists())

    def test_no_links(self):
        result = self.worker("ln -s /etc/passwd records/link")
        self.assertEqual(result.returncode, 74)
        self.assertFalse((self.out / "sha256").exists())

    def test_reject_corrupt_copy_before_publishing_receipt(self):
        records = self.work / "records"
        records.mkdir()
        self.out.mkdir()
        (records / "sample").write_bytes(b"payload")
        with patch.object(pub.shutil, "copyfileobj",
                          side_effect=lambda src, dst: dst.write(b"wrong")):
            with self.assertRaisesRegex(ValueError, "readback"):
                pub.publish(records, self.out)
        self.assertFalse((self.out / "sha256").exists())


if __name__ == "__main__":
    unittest.main()
