# Multi-GPU runtime qualification

Use a CPU allocation to compile both packages before reserving the GPUs.
Build and test in the identical RAPIDS image identified by the offline plan.
The build targets RTX PRO 6000 Blackwell (native `sm_120`), CUDA 12.9,
cuVS 26.06 and R 4.6.1. These programs never create jobs or upload files.
A build receipt alone does not demonstrate correct multi-GPU execution.

## Prepare offline

Use Python 3.10 or newer and Git. Keep the output outside the repositories.
Set `DEPS` to a local directory containing the CRAN source archives
`Rcpp_1.1.2.tar.gz`, `float_0.3-4.tar.gz` and `jsonlite_2.0.0.tar.gz`.
Also provide `gpuinfo-source.tar.gz`, the gzip Git archive of
`tkcaccia/gpuinfo` at commit `a1122acf1cdf59c2fb2e19283353f3231d85bde3`,
with prefix `gpuinfo/`. The packer enforces all four SHA-256 digests and
uses the [published dependency locks](../../resident-paired-20261211/runtime/recovery/locks).
The new runtime excludes the three Conda Faiss packages, adds GNU Patch
2.8 to the compiler environment and links the Faiss 1.11.0 source bundled
in faissR statically. Both build and restore reject external Faiss linkage.
GPU search still uses the cuVS CUDA library in the pinned image.

```sh
python3 -B prepare.py --faissR "$FAISS" --fastEmbedR "$EMBED" \
    --dependencies "$DEPS" --out "$OUT"
```

For the [four-card qualification](../README.md#four-card-deep1b-experiment),
append `--local-steps` to this command. It bundles the local-update sources
and builds `bin/local-step` and its checksum manifest. The resident Figure 6
worker instead requires `--resident-worker` for its KNN validator.

The two checkouts may contain candidate edits. Each entry in `plan.json`
records the base Git commit, whether the install inputs were modified and
the digest of the actual source tar file. Check the plan before release.
Only the package installation inputs are included. The packer rejects
unrecognized new source files, links and absent tracked inputs.
Changing any package file requires a fresh bundle and a fresh prebuild.

## CPU build

Mount `runtime-code.tar` read-only at `/runner/runtime-code.tar` and a new
private output prefix at `/results`. Pin `BUNDLE_SHA` to `archive_sha256`
from the offline plan. Use the plan's image digest and a finite timeout.
The build downloads only pinned dependency packages on the build node.

```sh
set -euo pipefail
printf '%s  /runner/runtime-code.tar\n' "$BUNDLE_SHA" | sha256sum --strict -c -
mkdir -m 700 /tmp/fer-build
tar -xf /runner/runtime-code.tar -C /tmp/fer-build
bash /tmp/fer-build/build.sh /results/build
```

The builder checks the package imports, NCCL, the cuVS graph import and
export symbols, PCA, t-SNE and UMAP symbols, and native CUDA machine code.
It writes `runtime.tar.gz` and then `receipt.json`. Check successful job
termination, compare the source and manifest digests to the offline plan
and verify the receipt digest independently before scheduling GPU work.

## Two-card test

Mount the preceding `build` directory read-only at `/runtime`. Stage
`restore.sh` and the chosen R qualification script read-only under `/runner`.
Verify both script digests in the job command. Set `RESTORE_SHA` and
`SOURCE_SHA` from the offline plan's `restore_sha256` and
`source_lock_sha256`. Set `RECEIPT_SHA` from the verified build receipt.
Set `FER_CARDS` to the allocated card count. The two-GPU example uses
the default of two. The four-card worker sets it to four. Use a separate
output directory. Verify the shared R helper before loading it.

```sh
set -euo pipefail
cd /runner
printf '%s  /runner/protocol.R\n' "$PROTOCOL_SHA" | sha256sum --strict -c -
printf '%s  /runner/restore.sh\n' "$RESTORE_SHA" | sha256sum --strict -c -
printf '%s  /runner/smoke.R\n' "$TEST_SHA" | sha256sum --strict -c -
bash /runner/restore.sh /runtime "$RECEIPT_SHA" "$SOURCE_SHA" /runner/smoke.R \
    "$INPUT" 131075 2 "$OUTPUT/metrics"
```

Arguments after the R script are forwarded. The script runs only after
the archive, installed libraries and the requested number of visible CUDA devices have
passed their checks. Use base R assertions or the installed packages.
This environment does not install testthat. Keep the results separate
from the historical Figure 6 measurements.

Use clean package sources for Figure 6. The [routing diagnostic](../knn-routing/)
uses a standalone header and does not modify either package.
