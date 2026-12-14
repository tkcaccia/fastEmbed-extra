# Replay the manuscript Figure 4

Extract `article-methods-baseline.pdf` from the manuscript replay archive.
Use this verified 20-page article with SHA-256 `80429fd12b840660ef9ba29691b5ec9d1b67e1bfe72ff49e35296dfab6155cb7`. Generate the CSV and vector figure from one receipt snapshot with `report.py`. Run the replay in the same Python environment with Matplotlib and PyMuPDF available.

```bash
python3 -B report.py "$snapshot" "$snapshot/figure4-resident"
python3 -B replay-figure4.py \
  --article article-methods-baseline.pdf \
  --receipts "$snapshot" \
  --table "$snapshot/figure4-resident.csv" \
  --figure "$snapshot/figure4-resident.pdf" \
  --output "$snapshot/fastEmbedR_JSS-figure4-review.pdf"
```

The replay checks the table against the same receipt snapshot and regenerates the figure to verify that the supplied vector page matches. It requires the RTX one-GPU baselines for both libraries' KNN, PCA and UMAP, plus fastEmbedR's RTX t-SNE. The one-card cuML t-SNE comparison requires the RTX fit or a verified CUDA allocation failure on the same RTX model. Pending cases prevent replacement. Terminal scaling failures remain visible in the table. The replay also requires a measured multi-GPU case and validates the recorded CUDA device counts, fit times, sampled memory and applicable quality fields for each plotted fit.

NVIDIA RTX cells tagged `provider_exit_recovery` can contribute timing and memory. The replay checks the provider and archive binding, the original worker and attempt checksums, the retained KNN recall, and the full layout's 50 million finite rows, exact byte count and checksum. Any recovered layout with missing numerical quality keeps those table fields blank. The figure caption identifies the recovery provenance. A corrupt recovery proof prevents replacement even if the corresponding quality file still exists.

For the one-card NVIDIA t-SNE capacity label, an authenticated partial
terminal and a matching full-size worker memory error establish the hardware
limit. The source, input and hardware joins keep that attempt separate from
the first one-card NVIDIA allocation. The figure uses a shared logarithmic
y-axis range across every row and includes only RTX PRO 6000 hardware.

The replay updates only the results passage on page 9, Figure 4 on page 13, and its discussion on page 17. It checks the rest of the article by text and rendered page digests, verifies numbering and the figure link, and writes a separate review PDF. The baseline PDF is preserved.

```bash
FIGURE4_BASE_ARTICLE=article-methods-baseline.pdf python3 -B test-replay-figure4.py -v
```

Tests fabricate receipt metadata and keep the marked proof in temporary storage. They do not use paid allocations or publish a result.
