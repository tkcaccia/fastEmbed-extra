"""Use the same prepared input order for all CPU and CUDA comparator displays."""

import csv
from pathlib import Path


COMPANION = Path(__file__).resolve().parents[3]
INPUTS = COMPANION / "benchmarks/linux/ada-table-s2-rerun-20261211/inputs/original-inputs.csv"
LABELS = {"COIL20": "COIL-20", "imagenet": "ImageNet"}


def order_inputs(names, *, sizes=None):
    with INPUTS.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 11 or len({r["dataset"] for r in records}) != 11:
        raise ValueError("Expected eleven distinct prepared comparator inputs")
    order = {}
    for row in records:
        label = LABELS.get(row["dataset"], row["display_name"])
        count = int(row["rows"])
        if count < 1:
            raise ValueError(f"Invalid input row count for {label}")
        for alias in {row["dataset"], row["display_name"], label}:
            if alias in order:
                raise ValueError(f"Ambiguous comparator input label {alias}")
            order[alias] = (count, label.casefold())
    names = list(names)
    if len(names) != 11 or any(name not in order for name in names):
        raise ValueError("Comparator display input names differ from the prepared inputs")
    if len({order[name] for name in names}) != 11:
        raise ValueError("Comparator display repeats a prepared input")
    if sizes and (set(sizes) != set(names) or any(sizes[n] != order[n][0] for n in names)):
        raise ValueError("CUDA fitted row counts differ from the prepared inputs")
    return sorted(names, key=order.__getitem__)
