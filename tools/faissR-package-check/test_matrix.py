import base64
import contextlib
import hashlib
import os
import sys
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location("matrix", Path(__file__).with_name("matrix.py"))
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)
spec = importlib.util.spec_from_file_location("summarize", Path(__file__).with_name("summarize.py"))
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)


class MatrixTests(unittest.TestCase):
    def test_powershell_literal(self):
        self.assertEqual(matrix.ps_quote("C:/a b/O'Brien"), "'C:/a b/O''Brien'")

    def test_encoded_command_roundtrip(self):
        text = "$env:R_HOME='C:/Program Files/R'; Write-Output 'ok'"
        encoded = matrix.powershell(text).split()[-1]
        self.assertEqual(base64.b64decode(encoded).decode("utf-16-le"), text)

    def test_nonzero_is_not_success(self):
        with tempfile.TemporaryFile(mode="w+") as log:
            with self.assertRaises(RuntimeError):
                matrix.run(["/bin/sh", "-c", "exit 7"], log)
            self.assertEqual(matrix.run(["/bin/sh", "-c", "exit 7"], log, False), 7)

    def test_invalid_target_name_is_rejected(self):
        with self.assertRaises(ValueError):
            matrix.execute({"name": "../escape"}, None, None, None, None, None)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.lab = Path(temporary.name).resolve()
        self.root = self.lab / "faissR repo"
        self.native = self.root / ".github/package-check"
        self.native.mkdir(parents=True)
        (self.root / "DESCRIPTION").write_text("Package: faissR\n")
        for name in matrix.NATIVE_FILES:
            path = self.native / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        (self.native / "untracked.json").write_text("local only")
        self.config = self.lab / "hosts.json"
        example = Path(__file__).with_name("hosts.example.json")
        self.config.write_bytes(example.read_bytes())
        self.archive = self.lab / "faissR_0.1.tar.gz"
        self.archive.write_bytes(b"independent archive fixture")
        self.output = self.lab / "run"

    def invoke(self, *more):
        argv = ["matrix.py", str(self.config), str(self.archive), str(self.output),
                "--commit", "fixture", "--faissr-root", str(self.root), *more]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(os.environ, {"PACKAGE_TEST_MIN_FREE_GIB": "0"}), \
                mock.patch.object(matrix, "run", return_value=0) as commands, \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(matrix.main(), 0)
            return [call.args[0] for call in commands.call_args_list]

    def test_snapshot_and_remote_destinations(self):
        calls = self.invoke()
        harness = self.output / "harness"
        actual = {p.relative_to(harness).as_posix()
                  for p in harness.rglob("*") if p.is_file()}
        self.assertEqual(actual, set(matrix.NATIVE_FILES))
        for line in (self.output / "harness.sha256").read_text().splitlines():
            checksum, name = line.split("  ")
            self.assertEqual(checksum, hashlib.sha256((self.output / name).read_bytes()).hexdigest())
        archived = self.output / "source" / self.archive.name
        self.assertEqual(archived.read_bytes(), self.archive.read_bytes())
        self.assertEqual((self.output / "source.sha256").read_text().split()[0],
                         hashlib.sha256(archived.read_bytes()).hexdigest())
        self.assertIn(str(harness / "macos.sh"), calls[0])
        self.assertIn(str(archived), calls[0])
        sends = [c[-2:] for c in calls if c[0] == "scp" and c[-2].startswith("/")]
        self.assertEqual(len(sends), 6)
        self.assertEqual({s[0] for s in sends}, {str(harness) + "/.", str(archived)})
        self.assertIn([str(harness) + "/.",
                       "windows-lab.invalid:r-package-test-lab/runs/run-windows-x64/harness/"], sends)
        commands = [c[-1] for c in calls if c[0] == "ssh"]
        self.assertTrue(any("sha256sum -c -" in cmd and
                            "/run-ubuntu24/harness/linux/run.sh" in cmd for cmd in commands))
        scripts = [base64.b64decode(c.split()[-1]).decode("utf-16-le")
                   for c in commands if "-EncodedCommand" in c]
        self.assertTrue(any("Get-FileHash" in s and
                            "C:/Users/user/r-package-test-lab/runs/run-windows-x64/harness/windows/run.ps1"
                            in s for s in scripts))
        self.assertNotIn(str(self.config), repr(calls))
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_only_and_collector(self):
        self.assertEqual(len(self.invoke("--only", "macos-arm64")), 1)
        result = self.output / "macos-arm64" / "results"
        result.mkdir()
        with self.assertRaises(FileNotFoundError):
            summarize.summarize(self.output)
        required = ("install", "smoke", "check", "check_complete",
                    "check_errors_warnings", "compiler_diagnostics", "check_notes_reviewed")
        (result / "status.csv").write_text("stage,exit_code\n" +
                                          "".join(f"{name},0\n" for name in required))
        log = result / "00check.log"
        log.write_text("* DONE\nStatus: OK\n")
        pkg = result / "library/faissR"
        (pkg / "libs").mkdir(parents=True)
        (pkg / "DESCRIPTION").write_text("NeedsCompilation: yes\n")
        with self.assertRaisesRegex(ValueError, "native library missing"):
            summarize.summarize(self.output)
        (pkg / "libs/faissR.so").write_bytes(b"hash fixture only")
        self.assertEqual(summarize.summarize(self.output)[0]["target"], "macos-arm64")
        log.write_text("* DONE\nStatus: 1 WARNING\n")
        with self.assertRaisesRegex(ValueError, "not clean"):
            summarize.summarize(self.output)
        (self.output / "source" / self.archive.name).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            summarize.summarize(self.output)

    def test_config_and_output_stay_private(self):
        for base in [self.root, matrix.COMPANION]:
            self.output = base / "test-results"
            with self.assertRaises(SystemExit):
                self.invoke()
            self.assertFalse(self.output.exists())
        self.output = self.lab / "run"
        self.config = self.native / "untracked.json"
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_wrong_package_and_indirect_runtime_file_are_rejected(self):
        description = self.root / "DESCRIPTION"
        description.write_text("Package: another\n")
        with self.assertRaisesRegex(ValueError, "faissR checkout"):
            self.invoke()
        description.write_text("Package: faissR\n")
        path = self.native / "run.R"
        path.unlink()
        path.symlink_to(self.config)
        with self.assertRaisesRegex(ValueError, "regular native harness"):
            self.invoke()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
