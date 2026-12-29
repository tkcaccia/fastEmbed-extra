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

## Follow-up with corrected normalization in both solvers

On one RTX 5060 Ti we tested a fourth combination. We corrected the
self-interaction term in the reference solver and in the filtered
two-phase calculation. Both received the same graph and saved native
CUDA PCA coordinates. The 50M control reproduced the corrected
cloud-start layout in the table byte for byte. After the first 250
updates, the two-phase version combined reciprocal terms and switched
to a filtered density field. It subtracted the interpolated self mass
from the power spectrum before filtering. All 750 updates ran in both
versions.

| Rows | Control (s) | Two-phase (s) | Time saved | Peak RAM (MiB) | Peak GPU (MiB) | Exact matches on 128 queries |
|---|---:|---:|---:|---:|---:|---:|
| 10M | 36.37 | 28.85 | 20.7% | 1,490 / 1,493 | 3,746 / 3,746 | 130 / 130 |
| 50M | 187.23 | 157.01 | 16.1% | 995 / 997 | 14,648 / 14,648 | 83 / 79 |

Each pair lists the control first. The clock includes plan setup, graph
ordering and verification, the transition and the optimizer. It excludes
data loading, KNN, calculating PCA, export and quality scoring. RAM is
the worker high-water mark. GPU usage is the sampled total on the card
during optimization, including the display. Differences in input loading
make the RAM levels unsuitable for estimating full-package memory scaling.
These are individual solver measurements outside the Figure 6 timers.

On 50M, the candidate retained 28,976,904 of 1.5 billion graph links
(1.931794%). The exact check on 8,194 queries gave 4,572 matches versus
4,638. On the 2,000-row panel, trustworthiness rose from 0.87773 to
0.87799, continuity was 0.85436 for both to five decimals, and
preservation rose from 29.10% to 29.12%. The candidate recovered 79
matches overall and 29 on the even subset, short of the required 88
and 38. We excluded it from the scaling comparison. The
[measurement record](two-phase.json) includes the input and output
digests, stage times, memory and all-row counts.

In that record, `graph_sha` hashes the repaired, one-based input IDs
in the loader's traversal order, row by row at 10M and column by column
at 50M. The independent checker's `graph_sha256` always uses row order.
This accounts for the two different digests of the same 50M graph.
The `followup` count uses 1,024 queries. At 10M this set includes the
128 primary queries, while at 50M the two sets are disjoint.
