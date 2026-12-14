#!/usr/bin/env python3
"""Compare new audited Table S2 receipts with its published fastEmbedR baseline."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


CASE = ("dataset", "runner", "method", "seed")
NATIVE = {"fastembedr_pca", "fastembedr_tsne", "fastembedr_umap", "fastembedr_umap_binary"}
IDENTITY = ("workers", "cpu_model", "feature_sha256", "quality_input_identity",
            "scope", "knn_boundary", "quality_rows")
STAGES = ("preprocess", "knn", "initialization", "embedding")
TERMINAL = {"pass", "fit_time_limit", "timeout", "fit_budget_exceeded", "memory_limit",
            "not_run_replication_policy", "failed", "recall_miss", "unsupported",
            "unavailable", "legacy_process_timeout", "killed_unclassified"}


def read_csv(path, fields):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        absent = set(fields) - set(rows.fieldnames or ())
        if absent:
            raise ValueError(f"{path} is missing {', '.join(sorted(absent))}")
        return list(rows)


def key(row):
    return tuple(row[field] for field in CASE)


def index(rows, identity):
    indexed = {}
    for row in rows:
        current = identity(row)
        if current in indexed:
            raise ValueError(f"Duplicate observation {current!r}")
        indexed[current] = row
    return indexed


def disposition(row):
    return row.get("completion_disposition") or row["status"]


def number(row, field):
    value = row.get(field)
    if value in (None, "", "NA", "nan"):
        return None
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid {field}: {value}")
    return result


def seconds(row):
    result = number(row, "seconds")
    if result is None or not 0 < result <= 7200:
        raise ValueError(f"Passing row {key(row)!r} has no time within the fit limit")
    return result


def selected_key(row):
    return (*key(row), row["slurm_job"], row.get("selected_run") or row["run"])


def pair_seed(older, selected, attempts):
    seed = older["seed"]
    old_state = disposition(older)
    new_state = disposition(selected) if selected else "pending"
    details = dict(
        dataset=older["dataset"], runner=older["runner"], method=older["method"], seed=seed,
        baseline_status=old_state, rerun_status=new_state,
        baseline_job=older["slurm_job"], rerun_job=selected["slurm_job"] if selected else "",
        baseline_seconds=seconds(older) if old_state == "pass" else None,
        rerun_seconds=seconds(selected) if new_state == "pass" else None,
        match_status="not_passing_in_both",
    )
    if old_state != "pass" or new_state != "pass":
        return details
    fresh = attempts.get(selected_key(selected))
    if fresh is None or fresh["status"] != "pass":
        raise ValueError(f"Passing selection {selected_key(selected)!r} lacks a passing attempt")
    if fresh["timeout_s"] != "7200" or fresh["workers"] != "4":
        raise ValueError(f"Rerun allocation differs from the four-core 7,200-s protocol for {key(fresh)!r}")
    if not math.isclose(seconds(fresh), details["rerun_seconds"], rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"Passing clock differs between the selected seed and attempt for {key(fresh)!r}")
    mismatches = [field for field in IDENTITY if not older[field] or older[field] != fresh[field]]
    details.update(
        match_status="matched" if not mismatches else "unmatched_metadata",
        differing_fields=" ".join(mismatches),
        baseline_backend=older["actual_backend"],
        rerun_backend=fresh["actual_backend"],
        baseline_image_sha256=older["image_sha256"],
        rerun_image_sha256=fresh["image_sha256"],
        baseline_recall_at_30=number(older, "recall_at_30"),
        rerun_recall_at_30=number(fresh, "recall_at_30"),
    )
    for stage in STAGES:
        field = f"{stage}_median_sec"
        details[f"baseline_{field}"] = number(older, field)
        details[f"rerun_{field}"] = number(fresh, field)
    if not mismatches:
        details["paired_time_ratio"] = details["rerun_seconds"] / details["baseline_seconds"]
    return details


def summarize(seeds, ratio_cutoff, seconds_cutoff):
    dataset, runner, method = (seeds[0][name] for name in CASE[:-1])
    matched = [row for row in seeds if row["match_status"] == "matched"]
    states = [row["rerun_status"] for row in seeds]
    result = dict(
        dataset=dataset, runner=runner, method=method,
        matched_seeds=" ".join(row["seed"] for row in matched),
        baseline_statuses=" ".join(row["baseline_status"] for row in seeds),
        rerun_statuses=" ".join(states),
        baseline_backends=" ".join(sorted({row["baseline_backend"] for row in matched})),
        rerun_backends=" ".join(sorted({row["rerun_backend"] for row in matched})),
        rerun_nonpass_for_baseline_pass=" ".join(
            f'{row["seed"]}:{row["rerun_status"]}' for row in seeds
            if row["baseline_status"] == "pass" and row["rerun_status"] in TERMINAL - {"pass"}
        ),
        slowdown_class="awaiting_three_matched_seeds",
    )
    if not matched:
        if all(s in TERMINAL for s in states):
            result["slowdown_class"] = "no_matched_passing_seeds"
        return result
    prior = median(row["baseline_seconds"] for row in matched)
    current = median(row["rerun_seconds"] for row in matched)
    ratio = current / prior
    difference = current - prior
    slower = sum(row["paired_time_ratio"] > 1 for row in matched)
    result.update(
        baseline_matched_median_seconds=prior, rerun_matched_median_seconds=current,
        difference_seconds=difference, ratio=ratio, percent_change=100 * (ratio - 1),
        slower_matched_seeds=slower,
        slower_than_threshold=ratio >= ratio_cutoff and difference >= seconds_cutoff,
    )
    if not all(state in TERMINAL for state in states):
        return result
    if len(matched) < 3:
        result["slowdown_class"] = "limited_matched_evidence"
    elif result["slower_than_threshold"] and slower >= 2:
        result["slowdown_class"] = "material_slowdown"
    elif result["slower_than_threshold"]:
        result["slowdown_class"] = "mixed_seed_directions"
    elif ratio >= ratio_cutoff:
        result["slowdown_class"] = "relative_increase_below_absolute_threshold"
    else:
        result["slowdown_class"] = "no_material_slowdown"
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Replayed baseline-cases.csv")
    parser.add_argument("rerun_attempts", type=Path, help="New report attempts.csv")
    parser.add_argument("rerun_seeds", type=Path, help="New report completion-audit.csv or seed-cases.csv")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--ratio-cutoff", type=float, default=1.20)
    parser.add_argument("--seconds-cutoff", type=float, default=1.0)
    args = parser.parse_args()
    if (not math.isfinite(args.ratio_cutoff) or args.ratio_cutoff <= 1
            or not math.isfinite(args.seconds_cutoff) or args.seconds_cutoff < 0):
        parser.error("The slowdown ratio must exceed one and the seconds threshold must be nonnegative")

    base_columns = (*CASE, "status", "slurm_job", "seconds")
    data_columns = (*IDENTITY, "actual_backend", "image_sha256")
    baseline = index(read_csv(args.baseline, (*base_columns, *data_columns)), key)
    selected = index(read_csv(args.rerun_seeds, (*base_columns, "selected_run")), key)
    attempts = index(read_csv(args.rerun_attempts, (
        *base_columns, *data_columns, "timeout_s", "run",
    )), selected_key)
    if len(baseline) != 462 or (set(selected) | {k[:4] for k in attempts}) - set(baseline):
        raise ValueError("Baseline coverage or rerun keys differ from the frozen 462-case matrix")

    groups = defaultdict(list)
    for identity, older in baseline.items():
        if older["method"] in NATIVE:
            result = pair_seed(older, selected.get(identity), attempts)
            groups[identity[:-1]].append(result)
    if len(groups) != 44 or any({row["seed"] for row in group} != {"42", "43", "44"}
                                for group in groups.values()):
        raise ValueError("The baseline lacks all 44 native groups and their prescribed seeds")
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = [summarize(rows, args.ratio_cutoff, args.seconds_cutoff) for rows in groups.values()]
    write_csv(args.output / "fastembedr-slowdown-seeds.csv", [
        row for rows in groups.values() for row in rows
    ])
    write_csv(args.output / "fastembedr-slowdowns.csv", summaries)
    print(f"{len(summaries)} groups, {sum(r['slowdown_class'] == 'material_slowdown' for r in summaries)} "
          "material slowdowns confirmed by three matched audited seeds.")


if __name__ == "__main__":
    main()
