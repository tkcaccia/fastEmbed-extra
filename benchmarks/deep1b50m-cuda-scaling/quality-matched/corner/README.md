# Deep1B UMAP checkpoint diagnostic

At the first checkpoint, the complete 50-million-row layout had the same
SHA-256 digest as the saved spectral initialization. The 42 rows selected
for inspection occupied 42 distinct positions. At the second checkpoint
all 42 occupied **(−16, 16)**. The second checkpoint passed the reload check.
The run stopped there by design.

## Experiment

A single GPU used the coordinated CUDA optimizer with a file-backed fuzzy
graph and seed 42. The optimizer kept its 200-epoch schedule. Checkpoint 1
follows index 0, when no pair is due. Checkpoint 2 follows index 1, the
first active update. Both checksums cover all 50 million pairs of float32
coordinates. Edge visits count logical graph entries, not optimizer updates.

The group was selected from a previous fit because its coordinates coincided.
The graph audit found 30 rows of degree 41 and 12 of degree 30. All 1,590
directed connections had weight one and stayed inside the group. This
targeted check establishes when these rows coincided. It cannot estimate
the frequency of this behavior, explain a global quality difference, or
establish how other optimizers behave.

## Interpretation

An independent CPU replay used the saved starting positions, including
the sampled negative targets. The model sums contributions at the frozen
positions before applying a coordinate bound of ±16. It estimates 606.03
units of attraction and 11,049.75 of repulsion, each calculated as the sum
of the 42 per-row vector magnitudes. These estimates describe the model. The GPU trace did not
record forces. Both the approximation to the CUDA power function and an ordinary
power calculation predicted the observed corner. The GPU trace records
coordinates after the bound was applied. It cannot verify the estimated
magnitudes before bounding.

Once all 42 positions coincide, the group's internal attractive differences
are zero. With all positions inside the square and a nonnegative repulsion
coefficient, repulsion at that corner can only point outwards or vanish.
This explains why the same bounded, synchronized update can retain the tie.

## Matched fits through epoch 200

The [four complete fits](paired-fits.csv) used the same stored fuzzy graph
and 50-step spectral start on a single GeForce RTX 5060 Ti. The elapsed
times cover optimization and output. They exclude KNN, graph preparation
and initialization. The board memory peak includes idle use. The two
seeds were 42 and 45. Under the coordinated update all 42 points still
coincided at the last epoch for both seeds. In-place updates kept all
42 positions distinct. They took less time but used more host RAM.

The first 2,000-row panel uses the query rows in the integrated RAPIDS
comparison. The second has no rows in common with the first. We ranked
neighbors within each panel. The verifier prints trustworthiness,
continuity and preservation at 30 neighbors for both panels in that
order, followed by a separate count of exact links in the full layout.
These scores support Supplementary Section 2.3. The two fastEmbedR
optimizers also differ in their accumulation of updates and may draw
different negative samples. The RAPIDS fit used another graph and start.

The separate full-layout test queried 1,024 points and compared their
30 closest points in the entire embedding with exact input neighbors.
For seed 42 the two update orders retained 150 and 162 of 30,720 links.
For seed 45 the counts were 148 and 151. These small differences do
not establish a general improvement. These local runs do not supply
any timing points in Figure 6.

## Verification

Run `python3 -IB verify.py` with Python 3.9 or later. The check uses only
the standard library. It verifies the bundle checksums, degree totals,
checkpoint relationships, and agreement of both modeled bounds with the
reported corner. It works offline and does not rerun the fit.

`diagnostic.json` records the source commits and SHA-256 digests for the
graph, layouts, diagnostic runner, and CPU replay. The large inputs,
individual observations and original receipts are outside this bundle.
Anyone holding the original receipts can additionally run
`python3 -IB verify.py --trace TRACE.json --report REPORT.json` to check
their digests and the extracted values. The offline check alone cannot
authenticate the underlying layouts or reconstruct the sampled forces.

For the implementation, see the [pair schedule](https://github.com/tkcaccia/fastEmbedR/blob/f3ef446f8bec1eaf9a58f46f2b76805b7dd515f8/src/umap_due.h),
[CUDA update](https://github.com/tkcaccia/fastEmbedR/blob/f3ef446f8bec1eaf9a58f46f2b76805b7dd515f8/src/embedding_cuda_kernels.cpp#L3189-L3253),
[coordinate bound](https://github.com/tkcaccia/fastEmbedR/blob/f3ef446f8bec1eaf9a58f46f2b76805b7dd515f8/src/embedding_cuda_kernels.cpp#L3320-L3339),
and [checkpoint writer](https://github.com/tkcaccia/fastEmbedR/blob/f3ef446f8bec1eaf9a58f46f2b76805b7dd515f8/src/massive_matrix.cpp#L9227-L9237).
