"""Verify the checks on one completed, monitored four-arm single-card run."""
import copy
from pathlib import Path
import sys
from check import summarize, unpack
from run import cases, prefix_digest
from tempfile import TemporaryDirectory
from hashlib import sha256
import struct


def reject(data):
    try:
        summarize(data)
    except ValueError:
        return
    raise AssertionError("corrupt run passed")


single = unpack(Path(sys.argv[1]), int(sys.argv[2]))
assert single["cards"] == 1
assert summarize([single])[0]["summary"]["tile4"]["logical_send_bytes"] == 0
first = single["seeds"][0]
for arm in ("local4b1", "local4b2"):
    bad = copy.deepcopy(single)
    bad["cases"][f"{arm}-{first}"]["layout"]["sha256"] = "changed"
    reject([bad])
reject([single, single])
for field in ("pairs", "sample", "seeds"):
    bad = copy.deepcopy(single)
    bad["placement"] = "ordinal" if single["placement"] != "ordinal" else "owner"
    bad[field] = None
    reject([single, bad])
assert list(cases([42, 43])) == ["42:1:1", "42:4:4", "42:4:1", "42:4:2",
                                "43:4:2", "43:4:1", "43:4:4", "43:1:1"]
with TemporaryDirectory() as tmp:
    p = Path(tmp) / "x"
    body = b"B" * 768
    p.write_bytes(struct.pack("<ii", 2, 96) + body)
    assert prefix_digest(p, 1) == sha256(body[:384]).hexdigest()
    assert prefix_digest(p, 2) == sha256(body).hexdigest()
    p.write_bytes(struct.pack("<ii", 2, 96) + body[:-1])
    try:
        prefix_digest(p, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated prefix accepted")
print("PASS single-card report, changed outputs, mismatches and feature checks")
