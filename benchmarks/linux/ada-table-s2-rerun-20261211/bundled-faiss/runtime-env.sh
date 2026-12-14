#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=''
export R_HOME=/opt/r46/lib/R
export PATH=/opt/r46/bin:/opt/conda/bin:/usr/local/bin:/usr/bin:/bin
export R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null
export R_LIBS_SITE=/opt/cagra-library:/opt/r46/lib/R/library
export LD_LIBRARY_PATH=/opt/r46/lib/R/lib:/opt/r46/lib:/opt/rapids/lib:/usr/local/cuda/lib:/usr/local/cuda/lib64:/opt/conda/lib:/opt/conda/targets/x86_64-linux/lib
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

unset FAISS_HOME FAISSR_NUMERICAL_LIBS INCLUDE_DIR LIB_DIR
export FAISSR_FAISS_SOURCE=bundled FAISSR_REQUIRE_FAISS=1
export FAISSR_USE_CUDA=0 FAISSR_REQUIRE_CUDA=0
export FAISSR_USE_CUVS=0 FAISSR_REQUIRE_CUVS=0 FAISSR_USE_CUVS_COMPACT=0
export FASTEMBEDR_USE_CUDA=0 FASTEMBEDR_REQUIRE_CUDA=0
export FASTEMBEDR_USE_NCCL=0 FASTEMBEDR_USE_CUVS=0 FASTEMBEDR_USE_RAFT=0
