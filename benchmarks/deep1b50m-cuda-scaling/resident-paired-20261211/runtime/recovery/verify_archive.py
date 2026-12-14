"""Check the three native libraries and input locks inside the exact runtime tar."""
import argparse
import hashlib
from pathlib import Path
import re
import tarfile


def check_runtime(root):
    lock = root / "library.sha256"
    expected = {}
    packages = {"gpuinfo", "faissR", "fastEmbedR"}
    for line in lock.read_text().splitlines():
        digest, name = line.split()
        match = re.fullmatch(r"lib/R/library/(gpuinfo|faissR|fastEmbedR)/libs/([^/]+)\.so", name)
        if not match or not re.fullmatch(r"[0-9a-f]{64}", digest) or match[1] not in packages:
            raise ValueError(f"Invalid library receipt entry: {name}")
        packages.remove(match[1])
        expected["r/" + name] = digest
    if packages:
        raise ValueError("The runtime must seal the libraries of all three packages")

    seals = ("source-lock.tsv", "library.sha256", "input.json", "input-evaluation.f32")
    expected.update({f"r/{name}": hashlib.sha256((root / name).read_bytes()).hexdigest()
                     for name in seals})
    seen = set()
    with tarfile.open(root / "runtime.tar", mode="r:") as archive:
        for item in archive:
            if item.name not in expected:
                continue
            if item.name in seen or not item.isfile():
                raise ValueError(f"Invalid runtime member: {item.name}")
            digest = hashlib.sha256()
            with archive.extractfile(item) as stream:
                for block in iter(lambda: stream.read(1024**2), b""):
                    digest.update(block)
            if digest.hexdigest() != expected[item.name]:
                raise ValueError(f"Runtime member differs: {item.name}")
            seen.add(item.name)
    if seen != expected.keys():
        raise ValueError("Runtime library or input receipt is missing")
    return sorted(expected.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    for filename, checked_hash in check_runtime(parser.parse_args().runtime):
        print(f"{checked_hash}  {filename}")
