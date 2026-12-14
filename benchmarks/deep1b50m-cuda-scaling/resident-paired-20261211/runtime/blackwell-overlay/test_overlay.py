import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from overlay import ARCH, LIBRARIES, PACKAGES, SEALS, SOURCE, canonical_json, checksum
from overlay import index, install_overlay, preflight, publish_overlay, verify_archive, verify_overlay


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.working = TemporaryDirectory()
        self.addCleanup(self.working.cleanup)
        self.root = Path(self.working.name)
        self.package = self.root / "pkgs"
        self.seals = self.root / "seals"
        self.dest = self.root / "blackwell-overlay-0123456789ab"
        self.seals.mkdir()
        self.dest.mkdir()
        for pkg in PACKAGES:
            top = self.package / pkg
            (top / "libs").mkdir(parents=True)
            (top / "DESCRIPTION").write_text(f"Package: {pkg}\n")
            (top / "libs" / f"{pkg}.so").write_bytes(f"{pkg}-test-library".encode())
        for name in SEALS:
            (self.seals / name).write_bytes(b"verified test fixture\n")
        self.source_lock = "".join(f"{pkg}\t{sha}\n" for pkg, sha in SOURCE.items()).encode()
        (self.seals / "source-lock.tsv").write_bytes(self.source_lock)
        self.native = "".join(f"{checksum((self.package / path).read_bytes())}  {receipt}\n"
                              for path, receipt in LIBRARIES.items()).encode()
        (self.seals / "library.sha256").write_bytes(self.native)

    def publish(self):
        job = "0123456789abcdef01234567"

        def ack(path, required, seconds):
            body = canonical_json(dict(required, job_id=job))
            path.write_bytes(body)
            return checksum(body)

        with patch("overlay.wait_for_ack", side_effect=ack):
            publish_overlay(self.package, self.seals, self.dest)
        sealed, manifest = index(self.dest)
        proof = (self.dest / "overlay-readback.json").read_bytes()
        receipt = dict(schema="fer-figure4-overlay-completed-v1", overlay_id=self.dest.name,
                       status="COMPLETED", job_id=job, manifest_sha256=checksum(sealed),
                       archive_sha256=manifest["archive_sha256"], readback_sha256=checksum(proof))
        (self.dest / "overlay-completed.json").write_bytes(canonical_json(receipt))
        return manifest

    def test_live_probe_requires_independent_round_trip(self):
        target = self.root / "blackwell-overlay-fedcba987654"
        with patch("overlay.wait_for_ack", return_value="a" * 64) as waiter:
            preflight(target)
        self.assertTrue((target / "probe.json").is_file())
        ack_path, receipt, seconds = waiter.call_args.args
        self.assertEqual(ack_path, target / "probe-readback.json")
        self.assertEqual(receipt["probe_sha256"], checksum((target / "probe.json").read_bytes()))
        self.assertEqual(seconds, 90)

    def test_publish_and_install_preserves_unrelated_dependencies(self):
        manifest = self.publish()
        self.assertEqual(manifest["arch"], ARCH)
        runtime = self.root / "r"
        library = runtime / "lib/R/library"
        for name in (*PACKAGES, "unrelated"):
            (library / name).mkdir(parents=True)
            (library / name / "base-only").write_bytes(b"base")
        (runtime / "source-lock.tsv").write_bytes(self.source_lock)
        install_overlay(self.dest, runtime, self.root / "incoming")
        for rel in LIBRARIES:
            self.assertEqual((library / rel).read_bytes(), (self.package / rel).read_bytes())
        self.assertTrue((library / "unrelated/base-only").is_file())
        self.assertEqual((runtime / "library.sha256").read_bytes(), self.native)

    def test_changed_chunk_and_missing_terminal_rejected(self):
        self.publish()
        receipt = self.dest / "overlay-completed.json"
        receipt.unlink()
        with self.assertRaises(FileNotFoundError):
            verify_overlay(self.dest)
        (self.dest / "part-0000").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            verify_overlay(self.dest, require_terminal=False)

    def test_tar_path_traversal_rejected(self):
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as tf:
            item = tarfile.TarInfo("faissR/../../outside")
            item.size = 1
            tf.addfile(item, io.BytesIO(b"x"))
        payload.seek(0)
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            verify_archive(payload, self.native, self.root / "incoming")

    def test_wrong_base_and_ack_rejected(self):
        self.publish()
        ack = self.dest / "overlay-completed.json"
        proof = json.loads(ack.read_bytes())
        proof["readback_sha256"] = "9" * 64
        ack.write_bytes(canonical_json(proof))
        with self.assertRaisesRegex(ValueError, "independently verified"):
            verify_overlay(self.dest)
        seal = self.dest / "overlay.json"
        doc = json.loads(seal.read_bytes())
        doc["base_raw_sha256"] = "9" * 64
        seal.write_bytes(canonical_json(doc))
        with self.assertRaisesRegex(ValueError, "approved source and H200 base"):
            verify_overlay(self.dest)


if __name__ == "__main__":
    unittest.main()
