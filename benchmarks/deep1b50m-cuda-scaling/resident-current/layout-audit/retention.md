# Deep1B 50M t-SNE neighborhood checks

The two-phase solver ran faster in single-card tests. Across three
starting layouts, it retained between 0.00089 and 0.00254 percentage
points fewer links than the reference when we compared every row with
the graph used for fitting. Its scores on the original 128 queries
improved in all three comparisons. The direction of this small change
thus depends on how we measure preservation.

## Why the two checks differ

In each of nine saved layouts we ranked all other points by 2D distance
from each query. We excluded the query itself and broke ties by smaller
row ID. We used two different input-space references.

* **Saved graph.** For every one of the 50 million rows, we compared
  its first 30 neighbors in 2D with the 30 links used for fitting.
  The denominator is 1.5 billion directed links. The graph is
  approximate and includes two replacement links in each of 17,309
  rows. The result measures how faithfully the layout preserves that
  graph.
* **Exact input distances.** For the original 128 queries and a separate
  set of 8,194, we compared the 30 nearest rows in 2D with the 30
  nearest in the original 96 dimensions, searching all 50 million
  rows in both spaces. The respective denominators are 3,840 and
  245,820. The even-position subtotal covers 64 of the first 128
  queries, with positions counted from one. It is not an additional
  independent sample.

| PCA start | Solver | Saved links retained | Graph retention | Exact, 128 | Even 64 | Exact, 8,194 |
|---|---|---:|---:|---:|---:|---:|
| Local | Reference | 29,077,302 | 1.938487% | 83 | 39 | 4,587 |
| Local | Corrected | 29,071,976 | 1.938132% | 74 | 35 | 4,546 |
| Local | Two-phase | 29,052,319 | 1.936821% | 86 | 40 | 4,531 |
| Cloud | Reference | 28,994,092 | 1.932939% | 82 | 30 | 4,615 |
| Cloud | Corrected | 29,006,094 | 1.933740% | 83 | 28 | 4,638 |
| Cloud | Two-phase | 28,980,750 | 1.932050% | 88 | 28 | 4,582 |
| Rescaled | Reference | 29,069,268 | 1.937951% | 75 | 34 | 4,541 |
| Rescaled | Corrected | 29,062,539 | 1.937503% | 73 | 34 | 4,638 |
| Rescaled | Two-phase | 29,031,213 | 1.935414% | 77 | 36 | 4,548 |

Local and cloud identify the origin of the saved CUDA PCA starts.
Rescaled uses the local scores with double-precision centering and a
joint scale before conversion to binary32. All fits used the same
repaired graph, seed 42, 30 neighbors, perplexity 30 and 250 exaggerated
plus 500 ordinary iterations. The corrected build includes a correction
for each point's interaction with itself on the interpolation grid.
The two-phase experiment keeps the reference solver through early
exaggeration, then pairs reciprocal attraction terms and uses a filtered
density field for repulsion. The three builds are separate comparisons.
They do not isolate the effect of one line of code.

## Decision for Figure 6

The four-card test requires at least 88 matches on the 128 queries and
38 on the even-position subset in the same fit. None of these nine
layouts passed both. In particular, the two-phase run with 88 matches
had 28 on the subset. We kept the original criteria. The historical
four-card layout used to set the reference was not retained in full,
so we cannot compute its all-row score. Small differences in the table
do not establish equivalence to that layout or reproducibility across
GPU counts. The comparison used saved starts and is excluded from
public-call scaling times.

The [checker and input formats](README.md#all-row-retention-of-a-supplied-graph)
allow independent verification with the corresponding saved files.
The [summary](retention.json) identifies every layout and graph by
SHA-256 and includes the counts at 5 and 10, the number of rows with
zero matches at 30, and hashes of row-level results. For each layout,
the all-row checker and the independent query search agreed on every
retained graph slot at 30 and on the overlap counts at 5 and 10 for
all 8,322 queries. These checks test the scoring procedure. They do
not measure how often a new t-SNE fit will reproduce the same scores.
