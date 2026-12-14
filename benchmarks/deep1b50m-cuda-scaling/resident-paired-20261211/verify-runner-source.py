"""Check the browsable Figure 4 source against the original launch archives."""

import csv
import hashlib
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "runner-source" / "ARCHIVE-MAP.tsv"


def verify():
    archives = {path.name: path for path in ROOT.glob("resident-*.tar")}
    with INDEX.open(newline="") as source_map:
        mapped = {}
        for row in csv.DictReader(source_map, delimiter="\t"):
            key = row["archive"], row["member"]
            if key in mapped or row["archive"] not in archives:
                raise ValueError(f"Duplicate or unknown archive member: {key}")
            mapped[key] = row

    verified = 0
    for archive, path in sorted(archives.items()):
        with tarfile.open(path) as bundle:
            for member in bundle:
                if not member.isfile() or member.name == "SHA256SUMS":
                    continue
                row = mapped.pop((archive, member.name))
                visible = (ROOT / row["source"]).resolve()
                if not visible.is_relative_to(ROOT):
                    raise ValueError(f"Source path escapes the benchmark directory: {visible}")
                content = bundle.extractfile(member).read()
                digest = hashlib.sha256(content).hexdigest()
                if digest != row["sha256"] or visible.read_bytes() != content:
                    raise ValueError(f"Source mismatch: {archive}:{member.name}")
                verified += 1

    if mapped:
        raise ValueError(f"Archive members not found: {sorted(mapped)}")
    print(f"Verified {verified} source mappings across {len(archives)} launch archives.")


if __name__ == "__main__":
    verify()
