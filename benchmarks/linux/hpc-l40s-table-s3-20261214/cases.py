"""Shared exact S3 allocation plan and offline preview."""

import argparse
import csv
from pathlib import Path
import shlex


ROOT = Path(__file__).resolve().parent
METHODS = ("fastembedr_tsne", "cuml_tsne", "fastembedr_umap", "cuml_umap")


def read_tsv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def paired_cases():
    inputs = read_tsv(ROOT / "inputs.tsv")
    plan = read_tsv(ROOT / "cases.tsv")
    dataset_names = [row["dataset"] for row in inputs]
    if len(set(dataset_names)) != 11 or len(plan) != 44:
        raise ValueError("S3 requires 11 inputs and four displayed methods")
    for index, row in enumerate(plan):
        method = METHODS[index % 4]
        expected = dict(case=str(index + 1), dataset=dataset_names[index // 4],
                        method=method, language="r_cuda" if method.startswith("fastembedr") else "python_cuda",
                        backend="cuda", storage="resident", seed="4", timed_repeats="5",
                        excluded_warmups="1", cpus="2", gpus="1", memory_mib="131072",
                        worker_budget_seconds="7200", timing_boundary="host_float32_to_host_result",
                        timing_scope="R_public_fit" if method.startswith("fastembedr") else "direct_Python_fit")
        if row != expected:
            raise ValueError(f"Changed S3 method or allocation at row {index + 1}")
    return plan


def preview(launch_lock, output):
    for row in paired_cases():
        index = int(row["case"])
        previous = [] if index == 1 else [f"--dependency=afterok:S3_CASE_{index-1:02d}"]
        command = ["sbatch", "--parsable", "--account=l40sfree", "--partition=l40s",
                   "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--gres=gpu:l40s:1",
                   "--mem=128G", "--time=02:15:00", "--signal=USR1@120",
                   "--kill-on-invalid-dep=yes", *previous, str(ROOT / "run-cell.sbatch"),
                   str(launch_lock), str(output), str(index)]
        print(f"S3_CASE_{index:02d}\t{row['dataset']}\t{row['method']}\t{shlex.join(command)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch_lock", type=Path, help="Future bound authorization/runtime/input receipt")
    parser.add_argument("output", type=Path, help="Future unique campaign result root")
    args = parser.parse_args()
    preview(args.launch_lock.absolute(), args.output.absolute())
