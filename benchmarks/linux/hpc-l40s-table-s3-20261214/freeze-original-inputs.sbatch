#!/bin/bash
#SBATCH --account=immunology
#SBATCH --partition=ada
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=fer-s3-seal-inputs
set -euo pipefail
test "$#" -eq 2
here=$(realpath -e -- "$1")
(cd "$here" && sha256sum --check --strict controls.sha256)
out=$(realpath -m -- "$2")
[[ "$out" == /scratch/firenze/NN/* && ! -e "$out" ]]
srun --exact --cpus-per-task=2 --cpu-bind=cores env PYTHONDONTWRITEBYTECODE=1 \
    python3 "$here/freeze-original-inputs.py" "$out"
