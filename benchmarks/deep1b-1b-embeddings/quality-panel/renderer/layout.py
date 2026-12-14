#!/usr/bin/env python3
"""Verify terminal float32 layouts and render every coordinate as a density bin."""

import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

BLOCK_BYTES = 2 * 1024 * 1024
ENGINE_SOURCE = Path(__file__).with_name("layout-density.cpp")
SHA256 = re.compile(r"[0-9a-f]{64}")
ALGORITHM = {"tsne": "t-SNE", "umap": "UMAP"}
BACKEND = {"cpu": "multicore CPU", "cuda": "CUDA", "metal": "Metal"}


def file_signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def stream_verified(engine, command, source, expected_digest):
    source.seek(0)
    digest = hashlib.sha256()
    with subprocess.Popen([engine, *command], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as worker:
        try:
            for payload in iter(lambda: source.read(BLOCK_BYTES), b""):
                digest.update(payload)
                worker.stdin.write(payload)
        except BrokenPipeError:
            pass
        finally:
            try:
                worker.stdin.close()
            except BrokenPipeError:
                pass
            worker.stdin = None
        output, errors = worker.communicate()
        if worker.returncode:
            raise ValueError(errors.decode().strip() or "Native layout pass failed")
    if digest.hexdigest() != expected_digest:
        raise ValueError("Coordinate SHA-256 differs from the terminal audit")
    return output.decode().strip()


def expected_audit(audit_path, rows):
    with audit_path.open("rb") as stream:
        raw_audit = stream.read(1024 * 1024 + 1)
    if len(raw_audit) > 1024 * 1024:
        raise ValueError("Coordinate audit exceeds its metadata limit")
    record = json.loads(raw_audit)
    if not isinstance(record, dict):
        raise ValueError("Coordinate audit must be a JSON object")
    digest = record.get("sha256")
    expected = {"finite_rows": rows, "dimensions": 2, "bytes": rows * 8}
    if any(type(record.get(key)) is not int or record[key] != expected_value
           for key, expected_value in expected.items()):
        raise ValueError("Terminal audit does not match the expected coordinate shape")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError("Terminal audit must include the SHA-256 of the complete layout")
    return digest, hashlib.sha256(raw_audit).hexdigest()


def read_grid(path, side):
    if not 16 <= side <= 2048 or path.stat().st_size != side * side * 8:
        raise ValueError("Grid extent does not match its recorded shape")
    grid = array("Q")
    if grid.itemsize != 8:
        raise ValueError("This platform cannot read uint64 bins")
    raw_grid = path.read_bytes()
    grid.frombytes(raw_grid)
    if sys.byteorder != "little":
        grid.byteswap()
    return grid, hashlib.sha256(raw_grid).hexdigest()


def padded_square(extent):
    x0, x1, y0, y1 = extent
    center_x, center_y = (x1 + x0) / 2, (y1 + y0) / 2
    width = max(x1 - x0, y1 - y0, 1e-12,
                max(abs(center_x), abs(center_y)) * 1e-12)
    radius = .513 * width
    return [center_x - radius, center_x + radius,
            center_y - radius, center_y + radius]


def aggregate(args):
    if (not 1 <= args.rows <= (2**64 - 1) // 8 or not 16 <= args.bins <= 2048
            or not args.hardware.strip() or not args.dataset.strip()):
        raise ValueError("Expected valid bounds, shape, and hardware and data-set labels")
    if args.require_ada_allocation and (
            args.backend != "cpu" or not os.environ.get("SLURM_JOB_ID")
            or os.environ.get("SLURM_JOB_PARTITION") != "ada"):
        raise ValueError("Run Ada layout aggregation inside an Ada CPU Slurm allocation")
    digest, audit_digest = expected_audit(args.audit, args.rows)
    args.output.mkdir(parents=False, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(dir=args.output) as staging:
            staging = Path(staging)
            engine = staging / "layout-density"
            subprocess.run([args.compiler, "-O3", "-std=c++17", str(ENGINE_SOURCE),
                            "-o", str(engine)], check=True)
            temporary_grid = staging / "density.u64"
            with args.input.open("rb") as layout:
                identity = file_signature(os.fstat(layout.fileno()))
                if identity[2] != args.rows * 8:
                    raise ValueError("Coordinate file does not match the expected shape")
                summary = json.loads(stream_verified(engine, ["bounds", str(args.rows)], layout, digest))
                actual_extent = summary.pop("extent")
                padded = padded_square(actual_extent)
                tails = json.loads(stream_verified(engine, [
                    "count", str(args.rows), str(args.bins), *map(str, padded),
                    *map(str, summary["sample_center"]), str(summary["sample_radius_q99"]),
                    str(temporary_grid)], layout, digest))
                collapsed = [axis + 1 for axis in range(2)
                             if actual_extent[2 * axis] == actual_extent[2 * axis + 1]]
                if (file_signature(os.fstat(layout.fileno())) != identity
                        or file_signature(args.input.stat()) != identity):
                    raise ValueError("Coordinate file identity changed during aggregation")
            grid, grid_digest = read_grid(temporary_grid, args.bins)
            points = sum(grid)
            if points != args.rows:
                raise ValueError(f"Density counted {points} rows, expected {args.rows}")
            record = dict(
                status="verified_full_extent", dataset=args.dataset, method=args.method,
                backend=args.backend, hardware=args.hardware, storage=args.storage,
                rows=args.rows, dimensions=2, coordinate_bytes=args.rows * 8,
                coordinate_file_identity=list(identity),
                coordinate_sha256=digest, terminal_audit_sha256=audit_digest,
                grid_sha256=grid_digest, bins_per_axis=args.bins,
                grid_dtype="little-endian uint64", points_counted=points,
                max_bin_count=max(grid), input_extent=actual_extent,
                rendered_extent=padded, sampling=False,
                color_transform="log10(1 + rows per bin)",
                coordinate_diagnostics={**summary, **tails, "collapsed_axes_one_based": collapsed},
                slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            )
            temporary_metadata = staging / "density.json"
            temporary_metadata.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
            temporary_grid.rename(args.output / temporary_grid.name)
            temporary_metadata.rename(args.output / temporary_metadata.name)
    except BaseException:
        # Aggregation may fail before any results have been published.
        if not any(args.output.iterdir()):
            args.output.rmdir()
        raise
    print(json.dumps(record, sort_keys=True, allow_nan=False))


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    meta = json.loads((args.bundle / "density.json").read_text())
    side = meta["bins_per_axis"]
    counts, digest = read_grid(args.bundle / "density.u64", side)
    if (meta["status"] != "verified_full_extent" or meta["sampling"]
            or digest != meta["grid_sha256"] or sum(counts) != meta["rows"]
            or meta["points_counted"] != meta["rows"] or max(counts) != meta["max_bin_count"]):
        raise ValueError("Grid fails its SHA-256 or all-row count audit")
    upper = args.max_count if args.max_count is not None else meta["max_bin_count"]
    if upper < meta["max_bin_count"]:
        raise ValueError("Color limit would hide the highest-density bins")
    layout = np.frombuffer(counts, dtype=np.uint64).reshape(side, side)
    values = np.ma.masked_where(layout == 0, np.log10(1.0 + layout))
    palette = plt.get_cmap("viridis").copy()
    palette.set_bad("white")
    fig, ax = plt.subplots(figsize=(7.8, 7.2), layout="constrained")
    low = math.log10(2)
    high = max(math.log10(1 + upper), low + 1e-9)
    image = ax.imshow(values, origin="lower", extent=meta["rendered_extent"],
                      cmap=palette, interpolation="nearest", aspect="equal",
                      vmin=low, vmax=high)
    fig.suptitle(f"{meta['dataset']} | {ALGORITHM[meta['method']]} | Full extent",
                 fontsize=15, fontweight="bold")
    ax.set_title(f"{meta['hardware']} | {BACKEND[meta['backend']]} | {meta['storage']}",
                 fontsize=10)
    ax.set_xlabel("Coordinate 1")
    ax.set_ylabel("Coordinate 2")
    colorbar = fig.colorbar(image, ax=ax, shrink=.82)
    colorbar.set_label("log10(1 + rows per bin)")
    if upper == 1:
        colorbar.set_ticks([low])
    fig.supxlabel(f"{meta['rows']:,} rows | {side} × {side} bins | All rows counted", fontsize=9)
    for extension in ("png", "pdf"):
        path = args.bundle / f"density.{extension}"
        if path.exists():
            raise FileExistsError(path)
    try:
        for extension in ("png", "pdf"):
            path = args.bundle / f"density.{extension}"
            with path.open("xb") as stream:
                fig.savefig(stream, format=extension, dpi=220)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    build = modes.add_parser("aggregate", help="Scan and verify terminal coordinates on their storage host")
    for key in ("input", "audit", "output"):
        build.add_argument("--" + key, type=Path, required=True)
    build.add_argument("--rows", type=int, required=True)
    build.add_argument("--bins", type=int, default=1024)
    build.add_argument("--dataset", default="Deep1B")
    build.add_argument("--method", choices=ALGORITHM, required=True)
    build.add_argument("--backend", choices=BACKEND, required=True)
    build.add_argument("--storage", choices=("resident", "file-backed"), required=True)
    build.add_argument("--hardware", required=True)
    build.add_argument("--compiler", default=os.environ.get("CXX", "c++"))
    build.add_argument("--require-ada-allocation", action="store_true")
    draw = modes.add_parser("render", help="Render the small, verified grid bundle")
    draw.add_argument("--bundle", type=Path, required=True)
    draw.add_argument("--max-count", type=int)
    args = parser.parse_args()
    try:
        (aggregate if args.action == "aggregate" else render)(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Layout verification failed: {error}\n")


if __name__ == "__main__":
    main()
