#!/bin/bash
#SBATCH --account=l40sfree
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=128G
#SBATCH --time=02:15:00
#SBATCH --signal=USR1@120
#SBATCH --job-name=fer-jss-s3-resident
set -euo pipefail
umask 077
test "$#" -eq 3
# The script may be copied into Slurm's spool. Resolve controls from the sealed lock.
lock=$(realpath -e -- "$1")
[[ "$lock" == /scratch/firenze/NN/* ]]
here=$(dirname "$lock")
(cd "$here" && sha256sum --check --strict controls.sha256)
exec srun --exact --ntasks=1 --cpus-per-task=2 --cpu-bind=cores \
    env PYTHONDONTWRITEBYTECODE=1 python3 "$here/run-cell.py" "$lock" "$2" "$3"
