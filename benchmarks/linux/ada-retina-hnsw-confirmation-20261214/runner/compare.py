"""Admit the prior KNN and verify exact CPU embedding pairs before reporting."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

METHODS = ("fastembedr_tsne", "fastembedr_umap", "fastembedr_umap_binary")
SEEDS = (42, 43, 44)
ARMS = ("stock", "candidate")
DATASET = "Macosko2015_retina"
FEATURE = "0947f2f999e286dbbe90b9b7a82946b79ee23566652a34e1aa0406bae22843ac"
STOCK = "0845b843166a14ecd5e12ef429f012ba622ffc0d564a0707e59d8c84cf23c676"
SELECTION = "299db904f79bdefc43c14c8a70e88fab1b90a2b785125cad2ec287aef1a07726"
PRIOR_HASH = "6c99f79c76f617f81ce5f41d76e19013096724e0542bdd2c4ef1e17bc7f2f5be"
QUALITY = ("trustworthiness", "preserve_at_30")
PACKAGES = ("faissR", "fastEmbedR", "gpuinfo")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text())


def one(path, delimiter=","):
    with path.open(newline="") as file:
        [row] = csv.DictReader(file, delimiter=delimiter)
    return row


def hash_ok(value):
    return bool(re.fullmatch("[0-9a-f]{64}", value))


def prerequisite(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == PRIOR_HASH,
            "KNN prerequisite differs from the accepted result of 1758504")
    receipt = load(path)
    require(receipt["schema"] == "fer-retina-adaptive-full-native-comparison-a1"
            and receipt["status"] == "screen_pass"
            and receipt["holdout_and_strict_guard"] is True
            and receipt["ten_percent_median_speed"] is True
            and receipt["fallback_seen"] >= 1
            and [row["seed"] for row in receipt["fits"]["candidate"]] == list(SEEDS)
            and all(min(row["first_half_mean"], row["second_half_mean"]) >= 0.99 and
                    row["final_native_guard_met"] is True
                    for row in receipt["fits"]["candidate"]),
            "KNN prerequisite did not pass its registered gates")


def namespace(root):
    scopes = {}
    for arm in ARMS:
        lines = [line.split("\t") for line in (root / f"{arm}-namespace.tsv").read_text().splitlines()]
        require([row[0] for row in lines] == list(PACKAGES), f"{arm} namespace has unexpected packages")
        for package, dll, digest in lines:
            require(dll == f"/opt/fer-ada-latest/library/{package}/libs/{package}.so" and
                    hash_ok(digest), f"{arm} has unexpected {package} path/hash")
        scopes[arm] = {package: digest for package, _, digest in lines}
    expected = (root / "candidate-local-native.sha256").read_text().split()[0]
    require(scopes["stock"]["faissR"] == STOCK and
            scopes["candidate"]["faissR"] == expected != STOCK and
            all(scopes["stock"][pkg] == scopes["candidate"][pkg] for pkg in PACKAGES[1:]),
            "Package bindings do not isolate the candidate faissR")
    return scopes


def fit(root, method, seed, arm):
    case = root / f"{method}-seed{seed}-{arm}"
    identity = f"{method} seed {seed} {arm}"
    require((case / "terminal.tsv").read_text().split() ==
            [method, str(seed), arm, "audited", "0"], f"Missing audited terminal for {identity}")
    row = one(case / "result.csv")
    case_id = one(case / "case.tsv", "\t")
    require((case_id["dataset"], case_id["method"], case_id["seed"], case_id["workers"])
            == (DATASET, method, str(seed), "4"), f"Wrong case manifest for {identity}")
    expected = {"dataset": DATASET, "method": method, "seed": str(seed),
                "n": "44808", "p": "50", "n_components": "2", "feature_sha256": FEATURE,
                "actual_backend": "cpu", "timing_scope": "R_public_fit", "quality_sample_n": "2000"}
    require(all(row[key] == value for key, value in expected.items()),
            f"Changed input, timing or backend for {identity}")
    if method == METHODS[0]:
        require((row["early_iterations"], row["normal_iterations"], row["perplexity"])
                == ("250", "750", "30"), f"Changed t-SNE schedule for {identity}")
    else:
        require(row["epochs_value"] == "200" and
                row["graph_mode"] == ("binary" if method.endswith("_binary") else "fuzzy"),
                f"Changed UMAP schedule or graph mode for {identity}")

    layout = load(case / "layout-audit.json")
    require(layout["status"] == "pass" and layout["rows"] == 44808
            and layout["quality_rows"] == 2000 and layout["dimensions"] == 2
            and layout["selection_sha256"] == SELECTION and hash_ok(layout["layout_sha256"]),
            f"Invalid full-layout audit for {identity}")
    knn = load(case / "knn-audit.json")
    halves = knn["mean_recall_by_half"]
    native = knn["native_hnsw"]
    require(knn["status"] == "pass" and knn["scope"] == "same_timed_public_call"
            and knn["independent_reference"] == "independent_float64_blas_l2"
            and knn["query_rows"] == 512 and len(halves) == 2
            and all(0.99 <= value <= 1.0 for value in halves)
            and native["backend_used"] == "faiss_hnsw" and native["target_recall"] == 0.99,
            f"Independent full-reference KNN gate failed for {identity}")
    if arm == "candidate":
        require(native["recall_status"] == "pilot_exact_reference_passed" and
                0.99 <= native["pilot_guard_recall"] <= native["pilot_recall"] <= 1.0,
                f"Candidate native KNN guard failed for {identity}")

    score = {key: float(row[key]) for key in QUALITY}
    require(all(0 <= value <= 1 for value in score.values()), f"Invalid quality score for {identity}")
    seconds = float(row["elapsed_median_sec"])
    clock = load(case / "fit-budget.json")
    require(clock["status"] == "finished" and 0 < seconds <= 180 and
            math.isclose(clock["measured_fit_seconds"], seconds, abs_tol=0.001),
            f"Changed public fit timing for {identity}")
    rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)",
                    (case / "process.time.txt").read_text())
    require(rss is not None and int(rss[1]) > 0, f"Missing measured peak RSS for {identity}")
    step = (case / "slurm-step-id").read_text().strip()
    cores = (case / "physical-cores.txt").read_text().splitlines()
    require(step == case_id["slurm_job"] and re.fullmatch(r"\d+\.\d+", step) and
            len(cores) == len(set(cores)) == 4, f"Incorrect placement receipt for {identity}")
    return dict(seed=seed, public_seconds=seconds, scores=score, peak_rss_kib=int(rss[1]),
                schedule={key: row[key] for key in ("early_iterations", "normal_iterations",
                                                     "epochs_value", "graph_mode", "perplexity")},
                fit_stage_seconds={key: float(value) for key, value in row.items()
                                   if key.endswith("_median_sec") and value},
                hnsw=native, independent_recall_halves=halves,
                layout_sha256=layout["layout_sha256"], step=step, physical_cores=cores)


def pairs(root):
    scopes = namespace(root)
    summary = {}
    placement = set()
    for method in METHODS:
        arms = {arm: [fit(root, method, seed, arm) for seed in SEEDS] for arm in ARMS}
        placement.update((case["step"], *case["physical_cores"]) for rows in arms.values() for case in rows)
        stock, candidate = [arms[arm] for arm in ARMS]
        deltas = {key: [c["scores"][key] - s["scores"][key] for s, c in zip(stock, candidate)]
                  for key in QUALITY}
        quality = all(abs(median(values)) <= 0.01 for values in deltas.values())
        medians = {arm: median(case["public_seconds"] for case in rows) for arm, rows in arms.items()}
        knn_medians = {arm: median(case["fit_stage_seconds"]["knn_median_sec"] for case in rows)
                       for arm, rows in arms.items()}
        require(all(math.isfinite(value) and value > 0 for value in knn_medians.values()),
                f"Missing or invalid complete public KNN stage for {method}")
        knn_speedup = knn_medians["stock"] / knn_medians["candidate"]
        faster_pairs = sum(c["public_seconds"] < s["public_seconds"] for s, c in zip(stock, candidate))
        ratio = medians["candidate"] / medians["stock"]
        material = abs(medians["candidate"] - medians["stock"]) >= 1 and max(ratio, 1 / ratio) >= 1.2
        summary[method] = dict(arms=arms, median_public_seconds=medians,
                               median_complete_knn_seconds=knn_medians, complete_knn_speedup=knn_speedup,
                               median_public_reduction_percent=100 * (1 - ratio), faster_pairs=faster_pairs,
                               table_s2_material_change=material, quality_deltas=deltas,
                               quality_gate=quality, speed_gate=knn_speedup >= 1.2 and ratio < 1)
    require(len(placement) == 1, "The nine pairs did not use the same owning step and four physical cores")
    passed = all(method["quality_gate"] and method["speed_gate"] for method in summary.values())
    path = root / "comparison.json"
    pending = path.with_suffix(".json.part")
    with pending.open("x") as stream:
        json.dump(dict(schema="fer-ada-retina-public-paired-a1", status="verified_comparison",
                       package_scopes=scopes, methods=summary,
                       promotion_screen="passed" if passed else "no_default"), stream, indent=2)
        stream.write("\n")
    pending.replace(path)


if __name__ == "__main__":
    action, path = sys.argv[1:]
    {"prerequisite": prerequisite, "namespace": namespace, "pairs": pairs}[action](Path(path))
