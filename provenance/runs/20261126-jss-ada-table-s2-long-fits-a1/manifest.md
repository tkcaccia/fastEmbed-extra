# Show the audited long fits in Supplementary Table S2

Table S2 gives 138 three-seed medians, six single observations
under the one-hour repetition rule, and ten groups with verified fit
or memory limits. The plot and table use the lowest-numbered eligible
seed for each of the six long-fit groups. The
[observation ledger](long-fit-observations.csv) identifies these
seeds and their original cases, timing scopes, and input and image
identities.

The three newly displayed FlowRepository observations are FIt-SNE
(4,183.927 s, seed 42), fastEmbedR binary UMAP (5,283.693 s, seed 42),
and uwot (7,055.677 s, seed 43). Every reported observation is
within the 7,200-second timing budget. The other eligible FIt-SNE
and binary UMAP times, the over-budget uwot attempt, and the skipped
repeats remain in the [terminal audit](../20261126-jss-ada-cpu-terminal-a46/manifest.md).
The newer release's FlowRepository fits use a separate image and
are tracked in the [current intake](../20261126-jss-current-flowrepository-intake-a3/manifest.md).

Five compact archives in the
[original ImageNet intake](../20261126-jss-ada-imagenet-terminal-a44/manifest.md)
are restored with their original SHA-256 checksums. Run `bash replay.sh NEW_OUTPUT`
from this directory. It recomputes all three original terminal
ledgers and their archived table, then checks the displayed Table S2
and Figures S1–S3 against a fresh render. Python and Matplotlib are
required. The original audit contains 422 eligible timings and
accounts for all 462 planned seed assignments.

The rebuilt article and supplement have 28 and 55 pages. Article
page 16 and supplement pages 4–7 were rendered and inspected.
The [PDF and auxiliary checksums](pdf-and-aux.sha256) identify the
inputs to the compiled replication index.
