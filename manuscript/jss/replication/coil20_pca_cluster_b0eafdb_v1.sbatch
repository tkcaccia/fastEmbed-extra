#!/bin/bash
#SBATCH --job-name=fer-jss-pca-cl
#SBATCH --account=immunology
#SBATCH --partition=ada
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/firenze/NN/benchmarks/jss_coil20_comp_b0eafdb_20261111_v1/logs/%j.out
#SBATCH --error=/scratch/firenze/NN/benchmarks/jss_coil20_comp_b0eafdb_20261111_v1/logs/%j.err
set -Eeuo pipefail
root=/scratch/firenze/NN/benchmarks/jss_coil20_comp_b0eafdb_20261111_v1
image=/scratch/firenze/NN/singularity/release_b0eafdb_20261110/fastembedr.sif
identity=/scratch/firenze/NN/singularity/release_b0eafdb_20261110/release_inputs/source-identity.txt
input=/scratch/firenze/NN/Data/COIL20/COIL20_float32.RData
worker=$root/coil20_pca_cluster_comparison.R
result=$root/results/$SLURM_JOB_ID
[[ ${SLURM_CPUS_PER_TASK:-} == 4 ]]
[[ -z ${CUDA_VISIBLE_DEVICES:-} || ${CUDA_VISIBLE_DEVICES:-} == NoDevFiles ]]
grep -qx 'FastEmbedRCommit=b0eafdb077c7e065a0f8e5c528ca4abdd3f98e2b' "$identity"
printf '%s  %s\n' \
  '1ba6ab986af5c3dff349ec0297cfcf58a29cf3d7bce0bacb586cfe869aad90ec' \
  "$worker" | sha256sum -c --status
printf '%s  %s\n' \
  '8e53030869bcfbc228edc06ca970e69b78ddae13fb188327e8899194d5841d66' \
  "$input" | sha256sum -c --status
printf '%s  %s\n' \
  'dd8facd2fc8a7487f7d8d9cf8a339da37cd47056631ec998286537da0f3d7296' \
  "$image" | sha256sum -c --status
test ! -e "$result"
mkdir "$result"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
singularity exec --bind /scratch/firenze/NN:/scratch/firenze/NN "$image" \
  /opt/r46/bin/Rscript --vanilla "$worker" "$input" "$result"
test -s "$result/metrics.json"
