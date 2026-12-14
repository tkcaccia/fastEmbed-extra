from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import unittest

from overlay import IMAGE, canonical_json, identity
import test_overlay

spec = spec_from_file_location("overlay_receiver", Path(__file__).with_name("receive-overlay.py"))
receiver = module_from_spec(spec)
spec.loader.exec_module(receiver)
BUCKET, PREFIX, receive = receiver.BUCKET, receiver.PREFIX, receiver.receive


class BucketFixture:
    def __init__(self, name, files, terminal):
        self.name = name
        self.prefix = f"{PREFIX}/{name}"
        self.files = {f"{self.prefix}/{key}": value for key, value in files.items()}
        self.terminal = terminal

    def whoami(self):
        return {"name": "tkcaccia"}

    def inspect_job(self, *, job_id, namespace):
        assert namespace == "tkcaccia"
        ready = f"{self.prefix}/overlay-readback.json" in self.files
        return SimpleNamespace(docker_image=IMAGE, flavor="cpu-xl", command=[self.name],
                               status=SimpleNamespace(stage=self.terminal if ready else "RUNNING"))

    def get_bucket_paths_info(self, bucket, names):
        assert bucket == BUCKET
        for name in names:
            if name in self.files:
                yield SimpleNamespace(path=name, size=len(self.files[name]))

    def download_bucket_files(self, bucket, files, *, raise_on_missing_files):
        assert bucket == BUCKET and raise_on_missing_files
        for source, destination in files:
            key = source if isinstance(source, str) else source.path
            Path(destination).write_bytes(self.files[key])

    def batch_bucket_files(self, bucket, *, add):
        assert bucket == BUCKET
        self.files.update({key: data for data, key in add})


class AuthenticatedReadback(unittest.TestCase):
    def base(self, stage):
        fixture = test_overlay.OverlayTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.publish()
        names = {"overlay-completed.json", "overlay-readback.json"}
        data = {p.name: p.read_bytes() for p in fixture.dest.iterdir() if p.name not in names}
        data["probe.json"] = canonical_json(dict(schema="fer-figure4-overlay-probe-v1",
                                                 **identity(fixture.dest.name)))
        return fixture, BucketFixture(fixture.dest.name, data, stage)

    def test_generator_api_acknowledges_exact_completed_job(self):
        fixture, api = self.base("COMPLETED")
        receive(api, "0123456789abcdef01234567", fixture.dest.name, fixture.root / "copy")
        for name in ("probe-readback.json", "overlay-readback.json", "overlay-completed.json"):
            self.assertIn(f"{api.prefix}/{name}", api.files)

    def test_failed_job_cannot_receive_completion_seal(self):
        fixture, api = self.base("ERROR")
        with self.assertRaisesRegex(ValueError, "unsuccessful job"):
            receive(api, "0123456789abcdef01234567", fixture.dest.name, fixture.root / "copy")
        self.assertNotIn(f"{api.prefix}/overlay-completed.json", api.files)


if __name__ == "__main__":
    unittest.main()
