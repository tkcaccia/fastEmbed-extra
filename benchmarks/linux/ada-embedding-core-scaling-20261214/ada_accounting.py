"""Collect compact Slurm records for the sealed resident CPU replay."""

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import tempfile


FIELDS = ("JobIDRaw%80", "JobID%80", "State%40", "ExitCode", "ReqCPUs",
          "NodeList%120", "Elapsed", "End")
FIRST = (0, 3)
REPEATS = (1, 2, 4, 5)


def read_submissions(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    submissions = {}
    phases = set()
    previous = {}
    started = set()
    for row in rows:
        job = row["array_job_id"]
        phase = row["phase"]
        dataset = row["dataset"]
        cores = int(row["bound_cores"])
        layout = {"first": FIRST, "repeats": REPEATS}
        slots = tuple(int(slot) for slot in row["array_slots"].split("%", 1)[0].split(","))
        expected_slots = layout.get(phase)
        case = (dataset, cores, phase)
        lane = row.get("lane", "legacy")
        if lane != "legacy" and lane != ("deep1b" if dataset == "deep1b10m" else "other"):
            raise ValueError(f"Unexpected scheduler lane for job {job}")
        dependency = row["dependency"]
        actual = row.get("scheduler_dependency", dependency)
        if (not re.fullmatch(r"[1-9][0-9]*", job) or job in submissions
                or not re.fullmatch(r"[A-Za-z0-9_-]+", dataset)
                or cores not in (1, 2, 4, 8, 12, 16, 24, 32, 40)
                or expected_slots is None or slots != expected_slots
                or case in phases or dependency != previous.get(lane, "-")
                or actual not in ("-", dependency)
                or (phase == "repeats" and actual != dependency)
                or (phase == "repeats" and (dataset, cores) not in started)):
            raise ValueError(f"Unexpected scheduler ledger entry for job {job}")
        submissions[job] = (dataset, cores, slots)
        phases.add(case)
        previous[lane] = job
        if phase == "first":
            started.add((dataset, cores))
    if not submissions:
        raise ValueError("The scheduler ledger contains no submitted arrays")
    return submissions


def accounting_rows(source):
    for line in source.splitlines():
        if not line.strip():
            continue
        parts = tuple(item.strip() for item in line.split("|"))
        if (len(parts) != len(FIELDS) or not parts[0] or not parts[1] or not parts[2]
                or not re.fullmatch(r"[0-9]+:[0-9]+", parts[3])
                or not parts[4].isdigit()):
            raise ValueError(f"Malformed compact Slurm record: {line}")
        yield parts


def case_tasks(rows, submissions, dataset):
    """Identify individual tasks even when scheduler termination precedes a shell receipt."""
    tasks = {}
    for raw, job, state, code, *_ in rows:
        match = re.fullmatch(r"([0-9]+)_([0-5])", job)
        if match is None:
            continue
        array, slot = match[1], int(match[2])
        planned_dataset, cores, slots = submissions[array]
        if dataset != planned_dataset or slot not in slots:
            raise ValueError(f"Unexpected Slurm task {job} in {dataset}")
        method = "tsne" if slot < 3 else "umap"
        key = (cores, method, 42 + slot % 3)
        if key in tasks:
            raise ValueError(f"Duplicate Slurm task for {key} in {dataset}")
        tasks[key] = dict(job=job, raw=raw, state=state, exit_code=code)
    return tasks


def write_snapshot(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        for row in rows:
            stream.write("|".join(row) + "\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def collect(root):
    submissions = read_submissions(root / "submission.tsv")
    environment = dict(os.environ, LC_ALL="C", TZ="UTC",
                       SLURM_TIME_FORMAT="%Y-%m-%dT%H:%M:%S")
    result = subprocess.run(
        ["sacct", "--allocations", "--noheader", "--parsable2",
         "--jobs", ",".join(submissions), "--format", ",".join(FIELDS)],
        env=environment, text=True, capture_output=True, check=True)
    datasets = {dataset: [] for dataset, _, _ in submissions.values()}
    for row in accounting_rows(result.stdout):
        array = re.split(r"[_\.]", row[1], maxsplit=1)[0]
        if array not in submissions:
            raise ValueError(f"Slurm returned an untracked job {row[1]}")
        datasets[submissions[array][0]].append(row)
    for dataset, rows in datasets.items():
        case_tasks(rows, submissions, dataset)
    for dataset, rows in datasets.items():
        write_snapshot(root / dataset / "slurm-raw.tsv", rows)
        print(f"{dataset}\t{len(rows)} scheduler records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    collect(parser.parse_args().run.resolve(strict=True))
