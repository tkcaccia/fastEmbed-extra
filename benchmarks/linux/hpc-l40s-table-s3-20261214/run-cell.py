"""Run one S3 resident call group under the bounded single-L40S supervisor."""

import csv
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from cases import ROOT, paired_cases
import supervise as lifecycle


def guard_allocation():
    expected = dict(SLURM_JOB_PARTITION="l40s", SLURM_JOB_ACCOUNT="l40sfree",
                    SLURM_JOB_NUM_NODES="1", SLURM_CPUS_PER_TASK="2")
    if (any(os.environ.get(key) != value for key, value in expected.items())
            or not os.environ.get("SLURM_JOB_ID", "").isdigit()
            or os.environ.get("SLURM_ARRAY_TASK_ID")):
        raise RuntimeError("One non-array L40S allocation with two CPUs is required")
    physical = set()
    for cpu in os.sched_getaffinity(0):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        physical.add(tuple((topology / field).read_text().strip() for field in
                           ("physical_package_id", "core_id")))
    if len(physical) != 2:
        raise RuntimeError("The Slurm step did not bind exactly two physical CPUs")


def sealed_path(path):
    payload = Path(path).resolve(strict=True)
    if not payload.is_relative_to("/scratch/firenze/NN"):
        raise RuntimeError(f"Unexpected shared path: {payload}")
    return payload


def checked_document(ref):
    path = sealed_path(ref["path"])
    if lifecycle.file_digest(path) != ref["sha256"]:
        raise RuntimeError(f"Changed qualification receipt: {path}")
    return json.loads(path.read_text())


def load_lock(path):
    lock = json.loads(path.read_text())
    for name in ("administrator_approval", "incident_cleanup"):
        receipt = checked_document(lock[name])
        if receipt.get("status") != "verified":
            raise RuntimeError(f"L40S launch condition lacks its verified receipt: {name}")
    source = dict(line.split("\t") for line in (ROOT / "source-lock.tsv").read_text().splitlines())
    runtime = checked_document(lock["cuda_runtime"])
    if (runtime["status"] != "verified" or runtime["package_source_ids"] != source
            or runtime["cuml_version"] != "26.6.0"):
        raise RuntimeError("The fresh image must bind the selected package and comparator sources")
    pilot = checked_document(lock["physical_pilot"])
    if (pilot.get("status") != "verified" or not pilot.get("cleanup_verified")
            or pilot.get("image_sha256") != runtime["image_sha256"]
            or pilot.get("methods") != {method: "cuda" for method in
                                        ("fastembedr_tsne", "cuml_tsne", "fastembedr_umap", "cuml_umap")}):
        raise RuntimeError("The one-L40S pilot must qualify these four CUDA calls with this image")
    image = sealed_path(runtime["image"])
    extent = image.stat()
    if ([extent.st_ino, extent.st_size, int(extent.st_mtime)] != runtime["image_compute_verified_identity"]
            or extent.st_mode & 0o222
            or lifecycle.file_digest(ROOT / "visible-gpus") != runtime["inventory_sha256"]):
        raise RuntimeError("Changed verified CUDA runtime or inventory helper")
    inputs = checked_document(lock["original_inputs"])
    if (inputs["status"] != "verified" or len(inputs["inputs"]) != 11 or
            any(not value.get("feature_source_match") for value in inputs["inputs"].values())):
        raise RuntimeError("The Ada input audit did not seal all eleven datasets")
    return image, runtime, inputs["inputs"]


def case_command(row, work, deadline):
    method = row["method"]
    input_root = "/scratch/firenze/NN/fastEmbedR-results/jss_validation/campaigns/20261017T091542Z_jssrepair_CCu2_paired/input"
    dataset = row["dataset"]
    if method.startswith("fastembedr_"):
        command = ["/opt/r46/bin/Rscript", "--vanilla", str(ROOT / "run_r_comparator.R"),
                   f"--input-root={input_root}", f"--output-root={work}",
                   "--full-dataset=TRUE", "--defer-quality=TRUE"]
    else:
        result = work / "workflow_comparators/python_cuda" / dataset / method
        result.mkdir(parents=True)
        command = ["/opt/conda/bin/python", str(ROOT / "run_python_comparator.py"),
                   "--input-dir", f"{input_root}/{dataset}/workflow_comparators",
                   "--output-dir", str(result), "--defer-quality"]
    return command + [f"--dataset={dataset}", f"--method={method}", "--backend=cuda",
                      "--seed=4", "--timing-reps=5", "--threads=2", "--n-components=2",
                      "--timeout-seconds=7200", f"--deadline-epoch={deadline}"]


def fit_disposition(case, metadata, row):
    result, = csv.DictReader((case / "result.csv").read_text().splitlines())
    outcome, = csv.DictReader((case / "status.csv").read_text().splitlines())
    quality, = csv.DictReader((case / "quality.csv").read_text().splitlines())
    repetitions = list(csv.DictReader((case / "timing_repetitions.csv").read_text().splitlines()))
    method, dataset = row["method"], row["dataset"]
    if (outcome["status"] not in ("success", "invalid_fitted_kl")
            or outcome["method"] != method or result["method"] != method
            or quality["method"] != method or result["dataset"] != dataset
            or int(result["n"]) != metadata["n"] or int(result["p"]) != metadata["p"]
            or int(quality["quality_sample_n"]) != metadata["quality_rows"]
            or not all(math.isfinite(float(quality[key])) and 0 <= float(quality[key]) <= 1
                       for key in ("trustworthiness", "preserve_at_30"))
            or result["backend"] != "cuda" or result["threads"] != "2"
            or result["timing_scope"] != row["timing_scope"]
            or result["timing_boundary"] != row["timing_boundary"]
            or not 1 <= len(repetitions) <= 5
            or not all(math.isfinite(float(rep["elapsed_sec"])) and float(rep["elapsed_sec"]) > 0
                       for rep in repetitions)):
        raise RuntimeError("Measurement or full-layout quality receipt does not match the sealed plan")
    valid_kl = True
    if method == "cuml_tsne":
        valid_kl = (result["fitted_kl_status"] == "valid"
                    and all(rep["fitted_kl_valid"] == "True" and int(rep["observed_iterations"]) == 1000
                            for rep in repetitions))
        if valid_kl != (outcome["status"] == "success"):
            raise RuntimeError("cuML fitted KL receipts disagree")
    if row["language"] == "r_cuda":
        with (case / "neighbor-preparation.csv").open(newline="") as stream:
            repairs = list(csv.DictReader(stream))
        warmup_excluded = result["warmup_excluded"].lower() == "true"
        expected_phases = ["warmup"] + ([f"timed_{i + 1}" for i in range(len(repetitions))]
                                        if warmup_excluded else [])
        slots = 2 if method == "fastembedr_tsne" else 1
        if ([record["phase"] for record in repairs] != expected_phases
                or any(int(record["slots"]) != slots or int(record["changed_rows"]) < 0
                       for record in repairs)):
            raise RuntimeError("Duplicate-aware input-preparation audit differs from completed fits")
    complete = len(repetitions) == 5 and result["warmup_excluded"].lower() == "true"
    may_publish = result["timing_eligible"].lower() == "true" and outcome["status"] == "success"
    if may_publish != (complete and valid_kl):
        raise RuntimeError("Timing eligibility differs from warmup, repetitions or fitted KL")
    status = "pass" if may_publish else "invalid_fitted_kl" if not valid_kl else "partial_budget"
    return dict(status=status, timed_repetitions=len(repetitions), timing_eligible=may_publish,
                method=method, dataset=dataset, backend="cuda", storage="resident")


def main():
    signal.signal(signal.SIGTERM, lifecycle.stop_signal)
    signal.signal(signal.SIGUSR1, lifecycle.stop_signal)
    guard_allocation()
    lock, root, index = Path(sys.argv[1]), sealed_path(sys.argv[2]), int(sys.argv[3])
    cases = paired_cases()
    if not 1 <= index <= len(cases):
        raise RuntimeError("Unknown S3 cell")
    row = cases[index - 1]
    image, runtime_receipt, inputs = load_lock(lock)
    metadata = inputs[row["dataset"]]
    for locked in metadata["files"].values():
        path = sealed_path(locked["path"])
        extent = path.stat()
        if [extent.st_ino, extent.st_size, extent.st_mtime_ns] != locked["stat"]:
            raise RuntimeError(f"Input changed after its Ada compute seal: {path}")
    here = root / f"s3-{index:02d}"
    here.mkdir(mode=0o700)
    try:
        if index > 1:
            prior = json.loads((root / f"s3-{index-1:02d}" / "terminal.json").read_text())
            if not prior["cleanup_verified"] or prior["status"] not in (
                    "pass", "invalid_fitted_kl", "partial_budget"):
                raise RuntimeError("The previous cell has no acceptable terminal cleanup record")
        runtime = shutil.which("apptainer") or shutil.which("singularity")
        if runtime is None:
            raise RuntimeError("Apptainer/Singularity is required")
        visible, uuids, inventory = lifecycle.assigned_devices(runtime, image, 1, ROOT, here, "NVIDIA L40S")
        lifecycle.write_json(here / "allocation.json", dict(devices=inventory, gpu_uuids=uuids,
            host=os.uname().nodename, job_id=os.environ["SLURM_JOB_ID"], cpus=2,
            image_sha256=runtime_receipt["image_sha256"], source=runtime_receipt["package_source_ids"]))
        with tempfile.TemporaryDirectory(prefix="fer-s3-", dir=os.environ.get("SLURM_TMPDIR", "/tmp")) as directory:
            work = Path(directory)
            mount = ["--cleanenv", "--no-home", "--bind", f"{ROOT}:{ROOT}:ro",
                     "--bind", f"{work}:{work}:rw",
                     "--bind", "/scratch/firenze/NN/Data:/scratch/firenze/NN/Data:ro",
                     "--bind", "/scratch/firenze/NN/fastEmbedR-results:/scratch/firenze/NN/fastEmbedR-results:ro"]
            env = "OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,NUMBA_NUM_THREADS=2"
            if home := runtime_receipt.get("r_library"):
                env += f",R_LIBS={home},R_LIBS_USER={home}"
            gpu_stage = here / "fit"
            gpu_stage.mkdir()
            deadline = int(time.time()) + int(row["worker_budget_seconds"])
            command = ["/usr/bin/time", "-v", "-o", str(here / "worker-rss.txt"), runtime,
                       "exec", "--nv", *mount, "--env", f"{env},CUDA_VISIBLE_DEVICES={visible[0]}",
                       str(image), *case_command(row, work, deadline)]
            lifecycle.supervised_call(command, uuids, gpu_stage, int(row["worker_budget_seconds"]) + 120)
            locked = json.loads((gpu_stage / "cleanup.json").read_text())
            if not locked["verified"] or lifecycle.ABORT:
                raise RuntimeError("GPU context cleanup is not verified")
            dataset, method = row["dataset"], row["method"]
            case = work / "workflow_comparators" / row["language"] / dataset / method
            for artifact in ("result.csv", "status.csv", "timing_repetitions.csv"):
                shutil.copyfile(case / artifact, here / artifact)
            if row["language"] == "r_cuda":
                shutil.copyfile(case / "neighbor-preparation.csv", here / "neighbor-preparation.csv")
            # Release GPU resources before the independent CPU quality audit.
            result = subprocess.run([runtime, "exec", *mount, "--env",
                f"{env},CUDA_VISIBLE_DEVICES=", str(image),
                "/opt/r46/bin/Rscript", "--vanilla", str(ROOT / "score_full_cuda_pair.R"),
                f"--dataset={dataset}", f"--method={method}", f"--output-root={work}",
                "--data-root=/scratch/firenze/NN/Data",
                "--input-root=/scratch/firenze/NN/fastEmbedR-results/jss_validation/campaigns/20261017T091542Z_jssrepair_CCu2_paired/input"],
                capture_output=True, text=True, timeout=300, check=False)
            (here / "quality.log").write_text(result.stdout + result.stderr)
            result.check_returncode()
            if lifecycle.ABORT:
                raise RuntimeError(lifecycle.ABORT)
            for artifact in ("quality.csv", "result_with_quality.csv"):
                shutil.copyfile(case / artifact, here / artifact)
            receipt = fit_disposition(here, metadata, row)
            lifecycle.write_json(here / "terminal.json", dict(receipt, cleanup_verified=True,
                coordinate_sha256=lifecycle.file_digest(case / "embedding.csv.gz")))
    except BaseException:
        lifecycle.write_json(here / "terminal.json", dict(status="failed",
            cleanup_verified=False, method=row["method"], dataset=row["dataset"]))
        raise


if __name__ == "__main__":
    main()
