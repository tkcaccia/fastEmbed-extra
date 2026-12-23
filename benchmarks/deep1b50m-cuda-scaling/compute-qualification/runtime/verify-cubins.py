"""Inspect actual CUDA ELF machine code in .nv_fatbin without a GPU."""
import argparse
from collections import Counter
import json
import mmap
from pathlib import Path
import struct

HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
SECTION = struct.Struct("<IIQQQQIIQQ")
IDENT = b"\x7fELF\x02\x01\x01"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fat_sections(data):
    header = HEADER.unpack_from(data)
    require(header[0].startswith(IDENT) and header[2] == 62, "Expected ELF64 x86_64")
    start, width, count, names = header[6], header[11], header[12], header[13]
    require(width == SECTION.size and 0 < names < count
            and 0 < start <= len(data) - count * width, "Invalid ELF section table")
    strings = SECTION.unpack_from(data, start + names * width)
    require(strings[4] + strings[5] <= len(data), "Invalid ELF section names")
    for item in range(count):
        name, _, _, _, offset, size, *_ = SECTION.unpack_from(data, start + item * width)
        if name < strings[5] and data[strings[4] + name:strings[4] + name + 11] == b".nv_fatbin\0":
            require(0 < size <= len(data) - offset, "Invalid CUDA fatbin section")
            yield offset, offset + size


def cuda_architecture(header):
    abi = header[0][8]
    require(abi in (7, 8), f"Unsupported CUDA ELF ABI version {abi}")
    # LLVM's EF_CUDA_SM and EF_CUDA_SM_MASK encode ABI v1 and v2 respectively.
    return (header[7] >> (8 if abi == 8 else 0)) & 255


def inspect_payload(data, spans):
    found = Counter()
    for start, stop in spans:
        offset = start
        while (offset := data.find(IDENT, offset, stop)) >= 0:
            if offset + HEADER.size <= stop:
                header = HEADER.unpack_from(data, offset)
                if header[2] == 190 and header[8] == HEADER.size:
                    found[cuda_architecture(header)] += 1
            offset += len(IDENT)
    return found


def inspect_file(path, targets, fatbin=False):
    with path.open("rb") as tool, mmap.mmap(tool.fileno(), 0, access=mmap.ACCESS_READ) as data:
        spans = [(0, len(data))] if fatbin else fat_sections(data)
        found = inspect_payload(data, spans)
    require(set(found) == set(targets),
            f"{path.name}: native SM codes {sorted(found)} differ from {list(targets)}")
    return {f"sm_{target}": found[target] for target in targets}


def inspect_library(path, targets):
    return inspect_file(path, targets)


def check(prefix, targets):
    return {pkg: inspect_library(
        prefix / "lib/R/library" / pkg / "libs" / f"{pkg}.so", targets)
        for pkg in ("faissR", "fastEmbedR")}


def main():
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("--fatbin", action="store_true")
    cli.add_argument("path", type=Path)
    cli.add_argument("targets", type=int, nargs="+")
    args = cli.parse_args()
    result = (inspect_file(args.path, args.targets, fatbin=True) if args.fatbin
              else check(args.path, args.targets))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
