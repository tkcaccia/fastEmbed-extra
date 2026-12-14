# Verify, inspect, or rerun the RTX Figure 6 campaign

The launch archives retain each historical job's exact source. [The source map](runner-source/ARCHIVE-MAP.tsv) maps each archive member to its readable copy. The [R worker](runner-source/resident-native-v3/native/fit.R), [RAPIDS worker](runner-source/shared/nvidia/worker.py), [controller](runner-source/resident-native-v3/pair.py), [launcher](runner-source/shared/launch.sh), [quality audit](runner-source/shared/score.py), [input receipt](runner-source/shared/input-receipt.json), and [source lock](source-lock.tsv) can be inspected individually.

## Replay the reported results offline

Run these commands from this directory with Python 3, Matplotlib, and standard utility tools installed.

```sh
sha256sum -c SOURCE_SHA256SUMS
sha256sum -c RECEIPTS_SHA256SUMS
python3 -B verify-runner-source.py
out=$(mktemp -d)
python3 -B report.py verified-receipts "$out/figure4-resident-rtx"
cmp figure4-resident-rtx.csv "$out/figure4-resident-rtx.csv"
```

The report reads [the frozen receipt snapshot](verified-receipts/collection.json) and writes a CSV, vector PDF, and PNG. The CSV comparison checks every published cell. [The manuscript replay](REPLAY-FIGURE4.md) also requires PyMuPDF and the exact article baseline in the manuscript replay archive. Retrieving fresh Hugging Face records is a separate read-only operation with authenticated access. [Receipt collection](COLLECT.md)

## Numerical workers and reviewed launches

| Figure 6 result | Sealed worker archive | Reviewed launch specs |
| --- | --- | --- |
| fastEmbedR/faissR at two, four, and eight GPUs | `resident-native-v3.tar` | [Two GPUs](jobs-a08b2065398a/native-rtx-pro-6000-g2.json), [four GPUs](jobs-a08b2065398a/native-rtx-pro-6000-g4.json), [eight GPUs](jobs-a08b2065398a/native-rtx-pro-6000-g8.json) |
| One-GPU fastEmbedR/faissR KNN and UMAP | `resident-native-v4.tar` | [One-GPU retry](jobs-d4bab36facd4/native-rtx-pro-6000-g1.json) |
| One-GPU fastEmbedR PCA and t-SNE | `resident-native-v2.tar` | [Original one-GPU allocation](jobs-023411a76f5c/native-rtx-pro-6000-g1.json) |
| RAPIDS cuVS KNN and cuML PCA/UMAP | `resident-pair-v1.tar` | [One GPU](jobs-1e60f79ebe4c/nvidia-rtx-pro-6000-g1.json), [two GPUs](jobs-1e60f79ebe4c/nvidia-rtx-pro-6000-g2.json), [four GPUs](jobs-1e60f79ebe4c/nvidia-rtx-pro-6000-g4.json), [eight GPUs](jobs-1e60f79ebe4c/nvidia-rtx-pro-6000-g8.json) |
| One-GPU cuML t-SNE capacity trial | `resident-nvidia-rtx-tsne-v2.tar` | [One-GPU t-SNE trial](jobs-b41117e65fc1/nvidia-rtx-pro-6000-g1.json) |

The JSON files describe reviewed historical allocations. A new execution needs independent authorization and budget review, a new run prefix and source lock, and immutable records for each attempt. The archived failed RTX launches retain their own receipts. `make-specs.py` prepares a new RTX allocation plan.

A from-scratch fit requires the pinned container image in the corresponding specification and access to its mounted input, runner, and result buckets. The worker reads `/data/base.mod10.100000000.fbin`, selects its first 50 million 96-dimensional float32 rows, and verifies its exact input digest. The input receipt pins the original file, the selected prefix, and the evaluation-row sample. The input vectors live in a separate data bucket. The repository preserves graph digests and exact-recall samples. Full neighbor arrays lived on each allocation's working disk.

The native RTX v3 and v4 launches assemble the CUDA 13 `sm_120` Blackwell package overlay into a pinned R dependency runtime. The historical paths and sealed consumer hash are in their reviewed specs. [Overlay assembly, retained library checksums, and runtime identity](runtime/blackwell-overlay/README.md) and [runtime build, readback protocol, and dependency locks](runtime/recovery/RECOVERY.md) document its dependencies. The original one-card v2 job used the [local RTX runtime build](build-local-rtx.sh). The overlay, container and R library binaries live in their source-locked stores. The source bindings and exact job commands are included here, and offline replay uses the saved measurement receipts.
