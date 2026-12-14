# Recovered paired CUDA quality receipts

The October 17 campaign `20261017T091542Z_jssrepair_CCu2_paired`
retains 66 result and status records for six methods on eleven full-source
inputs. Five repetitions at seed 4 supply each fit-time summary. The
independent R scorer used the fixed within-data-set quality sample after
each fit, with a maximum of 2,000 rows. The table reports the median of
the eleven paired differences between metrics on those samples.

| Pair | Quality pairs | Timing-eligible pairs | Median trustworthiness difference | Median Preserve@30 difference |
| --- | ---: | ---: | ---: | ---: |
| fastEmbedR t-SNE and cuML t-SNE | 11 | 10 | +0.01546 | +0.01223 |
| fastEmbedR UMAP and cuML UMAP | 11 | 11 | -0.00346 | -0.00055 |
| fastEmbedR binary UMAP and cuML UMAP | 11 | 11 | +0.00383 | +0.00800 |

The original final audit is `WARN`. On FlowRepository, cuML 26.06
t-SNE reported zero fitted KL. The R scorer measured sampled KL
2.224474 and trustworthiness 0.947135 on that layout. The paired quality
summary includes those rows. The timing eligibility flags exclude the
853.914-second median fit on that case. The sixth method, NOMAD,
contributes to the 66-case audit and is outside the three paired rows.
[Original audit](final_audit.txt) · [Pair-level crosswalk](pairs.csv)

The runtime used fastEmbedR `9978994018b8393c8907f26f086b54a126745bb9`
and image SHA-256 `91387e35888bdd61fbd75bff7add5cf4fca7b3b4bdc15522ab3eade78ea8ea2e`.
The archived [campaign manifest](campaign_manifest.txt) pins the package
archive, native library, and benchmark source. Each fit directory in the
receipts has its scheduler key, scope, repetitions, output status, and
post-fit quality record. The measurement directory records the executing
job key and device UUID. The case crosswalk retains both keys because
the dispatch task and measured worker were distinct. Input manifests
record full-source dimensions and the selected-row digests. The original
`score_full_cuda_pair.R` in the archived source records the shared
post-fit row selection. Feature matrices and layouts remain in the
original benchmark archive.

## Current Table S3 elapsed times

The current supplementary table displays elapsed times for fastEmbedR and
cuML t-SNE and fuzzy UMAP. Run from the companion root.

```sh
run=provenance/runs/20261125-jss-paired-cuda-quality-a1
work=$(mktemp -d)
(cd "$run" && sha256sum --check --strict SHA256SUMS)
mkdir "$work/receipts"
tar -xzf "$run/receipts.tar.gz" -C "$work/receipts"
python3 -B manuscript/jss/replication/supplement-evidence/render_archived_cuda_timings.py \
  "$work/receipts" "$work/timings.csv" "$work/timings.tex" \
  --check-pdf manuscript/jss/outputs/fastEmbedR_JSS_supplement.pdf
```

The timing replay verifies all 44 displayed cells. It retains the recorded
FlowRepository cuML t-SNE wall time in the case CSV and keeps it excluded
from the displayed table because the fitted objective is invalid.

## Historical quality diagnostic

The separate quality replay generates the original paired quality summary
and 33-row crosswalk. Use the verified extracted `RECEIPTS` directory.

```sh
python3 -B manuscript/jss/replication/supplement-evidence/render_paired_cuda_quality.py \
  RECEIPTS OUTPUT_PAIRS.csv OUTPUT_TABLE.tex
```

Both replays use the original receipts. The nested
`benchmark_source.tar.gz` is the exact original benchmark suite. Its
SHA-256 and inventory match the campaign manifest.
