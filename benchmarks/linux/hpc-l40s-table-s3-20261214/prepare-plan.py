"""Extract the eleven historical selections and the four Table S3 workflow calls."""
import argparse
import csv
import json
import math
from pathlib import Path


METHODS = (("r_cuda", "fastembedr_tsne"), ("python_cuda", "cuml_tsne"),
           ("r_cuda", "fastembedr_umap"), ("python_cuda", "cuml_umap"))
ARCHIVE = Path("/scratch/firenze/NN/fastEmbedR-results/jss_validation/campaigns"
               "/20261017T091542Z_jssrepair_CCu2_paired/input")
DATASETS = ("COIL20", "USPS", "FashionMNIST", "FlowRepository_FR-FCM-ZYRM_files",
            "flow18", "MNIST", "imagenet", "MetRef", "mass41", "TabulaMuris",
            "Macosko2015_retina")


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    inputs, cases = [], []
    flow = None
    for dataset in DATASETS:
        root = args.receipts / "input" / dataset
        feature_manifest, = table(root / "workflow_comparators/manifest.csv")
        source_manifest, = table(root / "manifest.csv")
        n, p, quality_n = (int(feature_manifest[field]) for field in ("n", "p", "quality_n"))
        selected_hash = feature_manifest["selected_rows_sha256"]
        assert feature_manifest["dataset"] == source_manifest["dataset"] == dataset
        assert feature_manifest["full_source"] == source_manifest["full_source"] == "TRUE"
        assert int(feature_manifest["source_n"]) == int(source_manifest["source_n"]) == n
        assert int(source_manifest["source_p"]) == p and len(selected_hash) == 64
        inputs.append(dict(dataset=dataset, n=n, p=p, evaluation_rows=quality_n,
                           input_dir=ARCHIVE / dataset, source_path=source_manifest["source_path"],
                           selection_sha256=selected_hash))
        for language, method in METHODS:
            fit = args.receipts / "results/workflow_comparators" / language / dataset / method
            result, = table(fit / "result.csv")
            repetitions = table(fit / "timing_repetitions.csv")
            assert len(repetitions) == int(result["timing_reps_requested"]) == int(result["timing_reps"]) == 5
            assert int(result["seed"]) == 4 and int(result["warmup_count"]) == 1
            assert int(float(result["method_timeout_seconds"])) == 7200
            assert all(math.isfinite(float(row["elapsed_sec"])) and
                       0 < float(row["elapsed_sec"]) < 3600 for row in repetitions)
            assert int(result["n"]) == n and int(result["p"]) == p
            cases.append(dict(case=len(cases) + 1, dataset=dataset, language=language,
                              method=method, backend="cuda", storage="resident",
                              seed=4, timed_repeats=5, excluded_warmups=1,
                              cpus=2, gpus=1, memory_mib=131072, worker_budget_seconds=7200,
                              timing_scope=result["timing_scope"], timing_boundary=result["timing_boundary"]))
            if dataset == "FlowRepository_FR-FCM-ZYRM_files" and method == "cuml_tsne":
                status, = table(fit / "status.csv")
                quality, = table(fit / "quality.csv")
                assert status["status"] == "invalid_fitted_kl" and result["timing_eligible"] == "False"
                flow = dict(result=result, repetitions=repetitions, status=status, quality=quality)
    assert len(inputs) == 11 and len(cases) == 44 and flow is not None
    write_table(args.destination / "inputs.tsv", inputs)
    write_table(args.destination / "cases.tsv", cases)
    with (args.destination / "historical-flowrepository-invalid-kl.json").open("x") as stream:
        json.dump(flow, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
