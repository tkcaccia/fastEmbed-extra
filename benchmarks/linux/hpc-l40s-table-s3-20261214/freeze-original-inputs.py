"""Bind the original full-row S3 payloads inside an Ada CPU allocation."""
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys

from cases import ROOT, paired_cases, read_tsv
from supervise import file_digest, write_json


def identity(path):
    extent = path.stat()
    return [extent.st_ino, extent.st_size, extent.st_mtime_ns]


def verify():
    if (os.environ.get("SLURM_JOB_PARTITION") != "ada"
            or not os.environ.get("SLURM_JOB_ID", "").isdigit()
            or any(os.environ.get(name) for name in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"))):
        raise RuntimeError("Historical payload checks belong in an Ada CPU allocation")
    paired_cases()
    observed = {r["dataset"]: r for r in read_tsv(ROOT / "ada-input-metadata.tsv")}
    original_image = Path("/scratch/firenze/NN/singularity/fastembedr_cuda.candidate_20261016_matrix.sif")
    historical_sha = "91387e35888bdd61fbd75bff7add5cf4fca7b3b4bdc15522ab3eade78ea8ea2e"
    runtime = shutil.which("apptainer") or shutil.which("singularity")
    if not runtime or file_digest(original_image) != historical_sha:
        raise RuntimeError("The original CPU-readable comparator image is needed to verify source decoding")
    compare = [runtime, "exec", "--cleanenv", "--no-home", "--env",
               "CUDA_VISIBLE_DEVICES=,OMP_NUM_THREADS=2,OPENBLAS_NUM_THREADS=1",
               "--bind", f"{ROOT}:{ROOT}:ro",
               "--bind", "/scratch/firenze/NN/Data:/scratch/firenze/NN/Data:ro",
               "--bind", "/scratch/firenze/NN/fastEmbedR-results:/scratch/firenze/NN/fastEmbedR-results:ro",
               str(original_image), "/opt/r46/bin/Rscript", "--vanilla",
               str(ROOT / "verify-original-float32.R")]
    output = {}
    for row in read_tsv(ROOT / "inputs.tsv"):
        name = row["dataset"]
        expected = observed[name]
        root = Path(row["input_dir"]).resolve(strict=True)
        manifest = root / "workflow_comparators/manifest.csv"
        if file_digest(manifest) != expected["manifest_sha256"]:
            raise ValueError(f"Archived manifest changed for {name}")
        source = Path(row["source_path"]).resolve(strict=True)
        paths = {"features": root / "workflow_comparators/data_float32.bin",
                 "rows": root / "workflow_comparators/rows_labels.csv",
                 "r_metadata": root / "matched_inputs.rds",
                 "manifest": manifest, "source": source}
        before = {key: identity(path) for key, path in paths.items()}
        if before["features"][1] != int(row["n"]) * int(row["p"]) * 4:
            raise ValueError(f"Wrong float32 extent for {name}")
        files = {key: dict(path=str(path), sha256=file_digest(path), stat=before[key])
                 for key, path in paths.items()}
        if files["rows"]["sha256"] != row["selection_sha256"]:
            raise ValueError(f"Original selection differs for {name}")
        with paths["rows"].open(newline="") as stream:
            count = quality = 0
            for count, item in enumerate(csv.DictReader(stream), 1):
                if (int(item["row"]) != count or int(item["source_row"]) != count
                        or item["quality_sample"] not in ("TRUE", "FALSE")):
                    raise ValueError(f"Full-row order differs for {name}")
                quality += item["quality_sample"] == "TRUE"
        if count != int(row["n"]) or quality != int(row["evaluation_rows"]):
            raise ValueError(f"Coverage differs for {name}")
        subprocess.run(compare + [name, str(paths["features"]), row["n"], row["p"]],
                       check=True, timeout=1200)
        if any(identity(path) != before[key] for key, path in paths.items()):
            raise ValueError(f"Payload changed during audit for {name}")
        output[name] = dict(n=int(row["n"]), p=int(row["p"]), quality_rows=quality,
                            feature_source_match=True, files=files)
    return dict(status="verified", ada_job_id=os.environ["SLURM_JOB_ID"], inputs=output)


if __name__ == "__main__":
    write_json(Path(sys.argv[1]), verify())
