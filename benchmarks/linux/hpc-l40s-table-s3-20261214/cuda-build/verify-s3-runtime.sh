#!/bin/bash
set -euo pipefail
controls=$1
destination=$2
cd "$destination"
test "$(cat build.terminal)" = COMPILED_AND_CPU_SMOKE_PASSED
cmp installed-source-lock.tsv "$controls/source-lock.tsv"
sha256sum --check --strict image.sha256
image="$PWD/resident-cuda.sif"
# Compile the inventory probe on this CPU allocation, with no visible GPU.
export CUDA_VISIBLE_DEVICES=''
singularity exec --cleanenv --no-home --bind "$controls:$controls:ro" \
    --bind "$PWD:$PWD:rw" "$image" /opt/conda/bin/nvcc \
    "$controls/visible-gpus.cu" -o "$PWD/visible-gpus"
singularity exec --cleanenv --no-home "$image" /opt/conda/bin/python -c \
    'from importlib.metadata import version; assert version("cuml") == "26.6.0"'
python3 - "$image" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

image = Path(sys.argv[1])
extent = image.stat()
packages = dict(line.split("\t") for line in Path("installed-source-lock.tsv").read_text().splitlines())
file_hash = Path("image.sha256").read_text().split()[0]
inventory = hashlib.sha256(Path("visible-gpus").read_bytes()).hexdigest()
with Path("cuda-runtime.json").open("x") as receipt:
    json.dump(dict(status="verified", image=str(image), image_sha256=file_hash,
        image_compute_verified_identity=[extent.st_ino, extent.st_size, int(extent.st_mtime)],
        package_source_ids=packages, inventory_sha256=inventory, cuml_version="26.6.0",
        r_library="/opt/cagra-library"), receipt, indent=2)
    receipt.write("\n")
PY
