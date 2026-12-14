#!/usr/bin/env python3
"""Measure exact neighborhood agreement within a fixed sample of full layouts."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import struct
import subprocess



ROWS = 1_000_000_000
DIMENSIONS = 96
SAMPLE = 2048
K = 30
SEED = b"fastEmbedR/Deep1B/final-quality-panel/v1/418/"
FEATURE_SHA256 = "851e2b4f65df1d3a76e6a57b6db4e2c425171d1f4a474342064912fc891411f6"
PANEL_SCHEMA = "fer-deep1b-quality-panel-v2"
SITES = {"chiamaka": ("cuda", "file-backed"), "mac": ("metal", "file-backed"),
         "ada": ("cpu", "resident")}
METHODS = {"tsne": (750, None), "umap": (None, 200)}
HASH = re.compile("[0-9a-f]{64}")
COMMIT = re.compile("[0-9a-f]{40}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_sha(value):
    require(isinstance(value, str) and HASH.fullmatch(value), "Expected a SHA-256")
    return value


def metadata(path):
    raw = read_small(path, 128 * 1024)
    return json.loads(raw), digest(raw)


def read_small(path, limit):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, f"Oversized receipt or payload: {path}")
    return raw


def write_json(path, payload):
    encoded = json.dumps(payload, indent=2, allow_nan=False).encode() + b"\n"
    with path.open("xb") as output:
        output.write(encoded)


def file_stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def valid_stamp(stamp):
    return isinstance(stamp, list) and len(stamp) == 5 and all(
        type(value) is int and value >= 0 for value in stamp)


def select_rows(rows, count):
    """Draw sorted one-based row IDs uniformly without replacement."""
    require(0 < count <= rows <= 2**64, "Invalid selection shape")
    selected = set()
    ceiling = 2**64 - (2**64 % rows)
    counter = 0
    while len(selected) < count:
        value = int.from_bytes(hashlib.sha256(
            SEED + counter.to_bytes(8, "big")).digest()[:8], "big")
        if value < ceiling:
            selected.add(value % rows + 1)
        counter += 1
    return sorted(selected)


@contextmanager
def stamped_reader(path, expected_stamp):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and file_stamp(info) == expected_stamp,
                f"File differs from its verified identity: {path}")
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        yield fd
        require(file_stamp(os.fstat(fd)) == expected_stamp
                and file_stamp(path.lstat()) == expected_stamp,
                f"File changed during sampled reads: {path}")
    finally:
        os.close(fd)


def read_f32_rows(fd, rows, columns, header_bytes):
    row_format = struct.Struct(f"<{columns}f")
    width = row_format.size
    data = bytearray()
    for row in rows:
        raw = os.pread(fd, width, header_bytes + (row - 1) * width)
        require(len(raw) == width, f"Incomplete float32 read at row {row}")
        require(all(map(math.isfinite, row_format.unpack(raw))),
                f"Sampled row {row} contains nonfinite values")
        data.extend(raw)
    return bytes(data)


def prepare(args):
    require(not args.output.exists() and not args.output.is_symlink(),
            "Choose a new output directory")
    source = args.source.resolve(strict=True)
    stamp = file_stamp(source.lstat())
    source_bytes = 8 + ROWS * DIMENSIONS * 4
    require(stamp[2] == source_bytes,
            "The original fbin extent is incorrect")
    rows = select_rows(ROWS, SAMPLE)
    with stamped_reader(source, stamp) as fd:
        require(os.pread(fd, 8, 0) == struct.pack("<II", ROWS, DIMENSIONS),
                "Expected the complete original Deep1B fbin header")
        features = read_f32_rows(fd, rows, DIMENSIONS, 8)
    require(digest(features) == FEATURE_SHA256,
            "Selected feature bytes differ from the frozen Deep1B sample")
    args.output.mkdir(mode=0o700)
    with (args.output / "features.f32").open("xb") as stream:
        stream.write(features)
    write_json(args.output / "panel.json", dict(
        schema=PANEL_SCHEMA, dataset="Deep1B",
        source_rows=ROWS, source_fbin_bytes=source_bytes, feature_dimensions=DIMENSIONS,
        selection_seed=SEED.decode(), row_index_base=1,
        row_ids=rows, feature_dtype="little-endian float32",
        feature_bytes=len(features), feature_sha256=FEATURE_SHA256))


def checked_panel(path):
    info, checksum = metadata(path)
    shape = info["source_rows"], info["feature_dimensions"]
    require(info["schema"] == PANEL_SCHEMA and
            info["dataset"] == "Deep1B" and all(type(x) is int for x in shape)
            and shape == (ROWS, DIMENSIONS), "Incorrect source data shape")
    rows = info["row_ids"]
    require(info["selection_seed"] == SEED.decode() and info["row_index_base"] == 1
            and isinstance(rows, list) and all(type(row) is int for row in rows)
            and rows == select_rows(ROWS, SAMPLE), "The fixed sample rows changed")
    require(info["source_fbin_bytes"] == 8 + ROWS * DIMENSIONS * 4,
            "Missing complete fbin extent")
    require(info["feature_bytes"] == SAMPLE * DIMENSIONS * 4
            and info["feature_dtype"] == "little-endian float32",
            "Incorrect feature payload shape")
    require(info["feature_sha256"] == FEATURE_SHA256,
            "Panel features differ from the frozen Deep1B sample")
    return info, checksum


def require_ada_compute():
    require(re.fullmatch(r"[0-9]+", os.getenv("SLURM_JOB_ID", ""))
            and os.getenv("SLURM_JOB_PARTITION") == "ada"
            and os.getenv("SLURM_JOB_NODELIST"), "Use an Ada Slurm compute allocation")
    nodes = subprocess.run(["scontrol", "show", "hostnames",
                            os.environ["SLURM_JOB_NODELIST"]], check=True,
                           text=True, capture_output=True, timeout=10).stdout.split()
    host = socket.gethostname().split(".")[0]
    require(host in [node.split(".")[0] for node in nodes],
            "This host is outside the Ada allocation")


def verified_input_identity(record):
    """Keep stored initializer digests distinct from an in-memory recipe."""
    graph = checked_sha(record["graph_sha256"])
    sha = record["initializer_sha256"]
    provenance = dict(graph_sha256=graph, initializer_sha256=sha)
    for key in ("graph_carrier_sha256", "graph_repair_sha256",
                "runtime_patch_sha256", "runtime_build_sha256"):
        if key in record:
            provenance[key] = checked_sha(record[key])
    recipe = record.get("initializer_provenance")
    if sha is not None:
        checked_sha(sha)
        require(recipe is None, "A stored initializer cannot also have a generation recipe")
    else:
        require((record["site"], record["method"]) == ("ada", "umap") and isinstance(recipe, dict),
                "Only the Ada resident spectral initializer has a recipe without a file digest")
        require(set(recipe) == {"kind", "seed", "iterations", "basis_columns",
                                "source_graph_sha256", "graph_repair_sha256"}
                and recipe["kind"] == "resident_cpu_spectral"
                and type(recipe["seed"]) is int and recipe["seed"] >= 0
                and all(type(recipe[key]) is int and recipe[key] > 0
                        for key in ("iterations", "basis_columns"))
                and recipe["source_graph_sha256"] == graph
                and recipe["graph_repair_sha256"] == provenance.get("graph_repair_sha256")
                and "graph_repair_sha256" in provenance,
                "Generated spectral initialization is missing its verified settings or graph")
        provenance["initializer_provenance"] = recipe
    return provenance


def checked_layout(terminal, audit, coordinate_proof):
    site, method = terminal["site"], terminal["method"]
    require(site in SITES and method in METHODS, "Unknown method or execution site")
    require((terminal["backend"], terminal["storage"]) == SITES[site]
            and terminal["status"] == "verified_full_fit"
            and type(terminal["exit_code"]) is int and terminal["exit_code"] == 0
            and terminal["cleanup"] == "clear", "The full fit has no clean terminal")
    schedule = terminal.get("completed_iterations"), terminal.get("completed_epochs")
    require(schedule == METHODS[method] and all(type(x) is int or x is None for x in schedule)
            and type(terminal["rows"]) is int and terminal["rows"] == ROWS
            and type(terminal["dimensions"]) is int and terminal["dimensions"] == 2,
            "Wrong full optimizer schedule or shape")
    hashes = terminal["package_commits"]
    require(set(hashes) == {"fastEmbedR", "faissR", "gpuinfo"}
            and all(isinstance(sha, str) and COMMIT.fullmatch(sha) for sha in hashes.values()),
            "Missing package source locks")
    checked_sha(terminal["terminal_evidence_sha256"])
    verified_input_identity(terminal)
    shape = (audit["finite_rows"], audit["dimensions"], audit["bytes"])
    require(all(type(x) is int for x in shape) and shape == (ROWS, 2, ROWS * 8),
            "The all-row coordinate audit is incomplete")
    sha = checked_sha(audit["sha256"])
    require(sha == terminal["layout_sha256"], "Terminal and coordinate audit digests differ")
    require(coordinate_proof["status"] == "verified_full_extent"
            and coordinate_proof["coordinate_sha256"] == sha
            and coordinate_proof["rows"] == ROWS
            and coordinate_proof["dimensions"] == 2
            and coordinate_proof["coordinate_bytes"] == ROWS * 8
            and coordinate_proof["points_counted"] == ROWS
            and coordinate_proof["sampling"] is False
            and (coordinate_proof["method"], coordinate_proof["backend"],
                 coordinate_proof["storage"]) == (method, *SITES[site]),
            "The verified read does not match this full coordinate audit")
    stamp = coordinate_proof["coordinate_file_identity"]
    require(valid_stamp(stamp) and stamp[2] == ROWS * 8,
            "The verified layout has no exact filesystem stamp")
    return stamp


def extract(args):
    if args.site == "ada":
        require_ada_compute()
    selected, panel_sha = checked_panel(args.panel)
    terminal, terminal_sha = metadata(args.terminal)
    evidence_sha = digest(read_small(args.terminal_evidence, 128 * 1024))
    audit, audit_sha = metadata(args.audit)
    proof, proof_sha = metadata(args.coordinate_proof)
    require(terminal["site"] == args.site and terminal["method"] == args.method,
            "The requested site and method do not match the terminal receipt")
    require(proof["terminal_audit_sha256"] == audit_sha,
            "The verified read binds a different coordinate audit")
    require(terminal["terminal_evidence_sha256"] == evidence_sha,
            "The verified fit receipt differs from its terminal provenance")
    stamp = checked_layout(terminal, audit, proof)
    with stamped_reader(args.layout, stamp) as fd:
        payload = read_f32_rows(fd, selected["row_ids"], 2, 0)
    args.output.mkdir(mode=0o700)
    with (args.output / "coordinates.f32").open("xb") as stream:
        stream.write(payload)
    write_json(args.output / "sample.json", dict(
        schema="fer-deep1b-layout-sample-v1",
        site=args.site, method=args.method, panel_sha256=panel_sha,
        coordinate_audit_sha256=audit_sha, coordinate_proof_sha256=proof_sha,
        full_terminal_sha256=terminal_sha, terminal_evidence_sha256=evidence_sha,
        layout_bytes=stamp[2],
        layout_sha256=audit["sha256"], coordinate_sample_rows=SAMPLE,
        coordinate_sample_sha256=digest(payload), row_index_base=1,
        **verified_input_identity(terminal),
        package_commits=terminal["package_commits"],
        slurm_job_id=os.getenv("SLURM_JOB_ID") if args.site == "ada" else None))


def paired_order(samples):
    import numpy as np

    values = samples.astype(np.float64)
    size = len(values)
    distances = np.empty((size, size), dtype=np.float64)
    for begin in range(0, size, 32):
        block = values[begin:begin + 32, None, :] - values[None, :, :]
        distances[begin:begin + len(block)] = np.einsum("ijk,ijk->ij", block, block)
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1, kind="stable")


def exact_ranks(features):
    import numpy as np

    return np.argsort(paired_order(features), axis=1)


def within_sample_metrics(ranks, coords, k):
    import numpy as np

    count = len(coords)
    require(1 <= k < count / 2 and ranks.shape == (count, count),
            "Invalid within-sample score shape")
    top = paired_order(coords)[:, :k]
    rank = np.take_along_axis(ranks, top, axis=1)
    penalty = np.maximum(rank - k + 1, 0).sum()
    return {
        f"trustworthiness_at_{k}": float(1 - 2 * penalty /
            (count * k * (2 * count - 3 * k - 1))),
        f"preservation_at_{k}": float(np.mean(rank < k)),
    }


def score(args):
    import numpy as np

    panel, panel_sha = checked_panel(args.panel)
    feature_bytes = panel["feature_bytes"]
    features = read_small(args.features, feature_bytes)
    require(len(features) == feature_bytes and digest(features) == panel["feature_sha256"],
            "Original feature sample differs from the sealed panel")
    original = np.frombuffer(features, dtype="<f4").reshape(SAMPLE, DIMENSIONS)
    require(np.isfinite(original).all(), "Nonfinite feature panel")
    ranks = exact_ranks(original)
    cases = {}
    for folder in args.samples:
        record, sample_sha = metadata(folder / "sample.json")
        site, method = record["site"], record["method"]
        slot = f"{site}-{method}"
        require(record["schema"] == "fer-deep1b-layout-sample-v1"
                and site in SITES and method in METHODS and slot not in cases
                and record["panel_sha256"] == panel_sha
                and record["coordinate_sample_rows"] == SAMPLE
                and record["layout_bytes"] == 8 * ROWS, "Wrong, unknown, or duplicate case")
        raw = read_small(folder / "coordinates.f32", SAMPLE * 8)
        require(len(raw) == SAMPLE * 8 and digest(raw) == record["coordinate_sample_sha256"],
                f"Coordinate sample changed for {slot}")
        coords = np.frombuffer(raw, dtype="<f4").reshape(SAMPLE, 2)
        require(np.isfinite(coords).all(), f"Nonfinite coordinates for {slot}")
        verified_input_identity(record)
        cases[slot] = dict(within_sample_metrics(ranks, coords, K), sample_sha256=sample_sha,
                           **record)
    expected = {f"{site}-{method}" for site in SITES for method in METHODS}
    write_json(args.output, dict(
        panel_sha256=panel_sha, feature_sha256=panel["feature_sha256"],
        dataset_rows=ROWS, sampled_rows=SAMPLE, k=K,
        metric_scope="exact Euclidean ranks within the same fixed rows",
        cases=cases, missing_slots=sorted(expected - cases.keys())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.set_defaults(function=prepare)
    for field in ("source", "output"):
        prep.add_argument(f"--{field}", type=Path, required=True)
    sample = commands.add_parser("extract")
    sample.set_defaults(function=extract)
    sample.add_argument("--site", required=True, choices=SITES)
    sample.add_argument("--method", required=True, choices=METHODS)
    for field in ("panel", "terminal", "terminal-evidence", "audit",
                  "coordinate-proof", "layout", "output"):
        sample.add_argument(f"--{field}", type=Path, required=True)
    compare = commands.add_parser("score")
    compare.set_defaults(function=score)
    for field in ("panel", "features", "output"):
        compare.add_argument(f"--{field}", type=Path, required=True)
    compare.add_argument("samples", nargs="+", type=Path)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
