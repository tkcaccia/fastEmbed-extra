"""Verify that the exact received package binaries contain the required CUDA cubins."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from overlay import verify_overlay


def inspect(library, architecture, cuobjdump):
    for package in ("faissR", "fastEmbedR"):
        native = library / package / "libs" / f"{package}.so"
        listing = subprocess.run([cuobjdump, "--list-elf", str(native)],
                                 check=True, capture_output=True, text=True).stdout
        found = set(re.findall(r"\.sm_(\d+)\.cubin", listing))
        if found != {architecture}:
            raise ValueError(f"{package} native CUDA architectures {sorted(found)} differ from sm_{architecture}")
        print(f"{package} sm_{architecture}")
        print(listing, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--overlay", type=Path)
    target.add_argument("--fixture", type=Path)
    parser.add_argument("--arch", choices=("90", "120"), default="120")
    parser.add_argument("--cuobjdump", default="/usr/bin/cuobjdump")
    args = parser.parse_args()
    if args.fixture:
        inspect(args.fixture, args.arch, args.cuobjdump)
    else:
        with TemporaryDirectory(prefix="fer-blackwell-cubin-") as tmp:
            root = Path(tmp)
            verify_overlay(args.overlay, root)
            inspect(root, args.arch, args.cuobjdump)
