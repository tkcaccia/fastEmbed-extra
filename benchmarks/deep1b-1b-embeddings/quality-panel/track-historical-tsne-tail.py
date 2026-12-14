#!/usr/bin/env python3
"""Track the fixed rows from the historical 1B t-SNE outlier investigation."""
import argparse
import ast
import io
import math
from pathlib import Path
from statistics import median
import struct
from zipfile import ZipFile

from panel import (ROWS, checked_layout, digest, metadata, read_f32_rows,
                   read_small, require, require_ada_compute, stamped_reader,
                   write_json)

SELECTION_SHA = "cf38b2fe85150a4ae90ec16acecf2ee1f76699a0b85b8ef752307a07b34d5fa4"
GROUPS_SHA = "c7aeeb4eefe834dba839367e19898b3e403175fa13597f16dc2f0d073e586899"


def read_row_ids(archive, key, count):
    """Decode the frozen NumPy 1.0 little-endian int64 row list."""
    with archive.open(key + ".npy") as member:
        require(member.read(8) == b"\x93NUMPY\x01\x00", "Unexpected NPY row format")
        header_size, = struct.unpack("<H", member.read(2))
        header = ast.literal_eval(member.read(header_size).decode("ascii").strip())
        require(header == dict(descr="<i8", fortran_order=False, shape=(count,)),
                "Unexpected NPY row shape or dtype")
        payload = member.read(8 * count + 1)
    require(len(payload) == 8 * count, "Invalid NPY row payload size")
    return [value + 1 for (value,) in struct.iter_unpack("<q", payload)]


def load_selection(archive, group_file):
    raw_selection = read_small(archive, 256 * 1024)
    raw_groups = read_small(group_file, 128 * 1024)
    require(digest(raw_selection) == SELECTION_SHA and digest(raw_groups) == GROUPS_SHA,
            "Unexpected historical row or group selection")
    sizes = {"arc": 7271, "far": 8518, "control": 2048}
    with ZipFile(io.BytesIO(raw_selection)) as data:
        sets = {key: read_row_ids(data, key, count) for key, count in sizes.items()}
    for key in sizes:
        rows = sets[key]
        require(0 < rows[0] <= rows[-1] <= ROWS
                and all(left < right for left, right in zip(rows, rows[1:])),
                f"Invalid historical {key} row set")
    grouped_rows, group_ids = zip(*struct.iter_unpack("<II", raw_groups))
    far = set(sets["far"])
    require(list(grouped_rows) == sets["far"] and len(set(group_ids)) == 45
            and far.issuperset(sets["arc"]) and far.isdisjoint(sets["control"]),
            "Historical groups and row sets disagree")
    return sets, group_ids


def q95(values):
    ordered = sorted(values)
    index = .95 * (len(ordered) - 1)
    lo = int(index)
    return ordered[lo] + (index - lo) * (ordered[math.ceil(index)] - ordered[lo])


def summary(values):
    return dict(rows=len(values), median_relative_radius=median(values),
                q95_relative_radius=q95(values), maximum_relative_radius=max(values),
                rows_above_1_5_times_control_q95=sum(value > 1.5 for value in values))


def measure(far_coords, control_coords, arc_mask, groups):
    center = [math.fsum(column) / len(control_coords) for column in zip(*control_coords)]
    control_radii = [math.hypot(x - center[0], y - center[1]) for x, y in control_coords]
    scale = q95(control_radii)
    require(math.isfinite(scale) and scale > 0, "Control rows have no usable radial scale")
    far_radii = [math.hypot(x - center[0], y - center[1]) / scale for x, y in far_coords]
    by_group = {}
    for group, radius in zip(groups, far_radii):
        by_group.setdefault(group, []).append(radius)
    return dict(control_center=center, control_q95_radius=scale,
                control=summary([radius / scale for radius in control_radii]),
                historically_marked_arc=summary([r for r, marked in zip(far_radii, arc_mask) if marked]),
                historically_radially_distant=summary(far_radii),
                historical_duplicate_groups={str(group): summary(by_group[group])
                                             for group in sorted(by_group)})


def coordinates(path, stamp, sets):
    rows = sorted(sets["far"] + sets["control"])
    with stamped_reader(path, stamp) as f:
        data = dict(zip(rows, struct.iter_unpack("<ff", read_f32_rows(f, rows, 2, 0))))
    return tuple([data[row] for row in sets[key]] for key in ("far", "control"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "groups", "layout", "terminal", "audit", "density",
                 "terminal-evidence", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    terminal, terminal_sha = metadata(args.terminal)
    audit, audit_sha = metadata(args.audit)
    density, density_sha = metadata(args.density)
    require(terminal["method"] == "tsne", "These historical rows identify a t-SNE artifact")
    if terminal["site"] == "ada":
        require_ada_compute()
    require(density["terminal_audit_sha256"] == audit_sha
            and terminal["terminal_evidence_sha256"] == digest(read_small(args.terminal_evidence, 128 * 1024)),
            "The fit and density receipts do not refer to the supplied audit evidence")
    stamp = checked_layout(terminal, audit, density)
    sets, groups = load_selection(args.selection, args.groups)
    far, control = coordinates(args.layout, stamp, sets)
    marked = set(sets["arc"])
    metrics = measure(far, control, [row in marked for row in sets["far"]], groups)
    write_json(args.output, dict(schema="fer-historical-tsne-tail-v1", site=terminal["site"],
               layout_sha256=audit["sha256"], full_terminal_sha256=terminal_sha,
               density_sha256=density_sha, selection_sha256=SELECTION_SHA,
               groups_sha256=GROUPS_SHA, metrics=metrics))


if __name__ == "__main__":
    main()
