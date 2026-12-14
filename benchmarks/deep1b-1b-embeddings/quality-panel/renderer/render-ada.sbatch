#!/usr/bin/env bash
#SBATCH --job-name=fer-layout-density
#SBATCH --partition=ada
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=01:00:00
set -euo pipefail
script_dir="${FER_DENSITY_TOOLS:?Set FER_DENSITY_TOOLS to the verified renderer directory}"
export OMP_NUM_THREADS=1
exec python3 "$script_dir/layout.py" aggregate --require-ada-allocation --backend cpu "$@"
