# Do graph partitions reduce communication for UMAP?

On a saved Deep1B 1M fuzzy graph, grouping nearby rows reduced the number
of edges that cross partitions. Once negative sampling was included,
almost every remote coordinate was still read at epochs 100 and 199.
Keep the dense coordinate exchange for the optimizer. A separate experiment
could test sparse returns of positive-edge updates or sparse coordinate
exchange for spectral initialization. Those changes would require new
communication code. The current collectives move the same amount of data
for both assignments.

## Host measurements

The input has 1,000,000 rows and 50,299,866 directed edges. Each row and
its outgoing edges belong to one owner. All endpoints, edge directions,
weights, CSR order and sampling IDs remain unchanged. The baseline uses
contiguous ranges. For the alternative we initialize three scalar values
per vertex from deterministic hashes of its original ID, take 12 weighted
neighbor-averaging steps and bisect at each successive coordinate median.
Ties use the original ID. Each split preserves equal row counts.

| Owners | Crossing edges, contiguous | Crossing edges, balanced | Busiest owner's edges above mean, balanced | Crossing positive updates, balanced | Busiest owner's positive updates above mean, balanced |
|---:|---:|---:|---:|---:|---:|
| 2 | 50.00% | 15.70% | 0.74% | 13.45% | 0.24% |
| 4 | 75.00% | 29.26% | 0.88% | 25.38% | 0.50% |
| 8 | 87.50% | 39.27% | 4.12% | 34.42% | 1.97% |

[Partition statistics](partitions.csv) also cover 4 and 8 passes. Over
200 zero-based epochs the positive sample count for an eligible edge
telescopes to floor(199 / period). All assignments give the same
1,764,375,448 positive samples. Across all graph edges, distinct remote
rows needed per consumer for a full spectral pass amount to 79.29%,
66.38% and 50.26% of a dense exchange for 2, 4 and 8 owners respectively.

## Actual requests at three epochs

Each entry below is a percentage of N × (owners − 1) possible remote
row copies. A row requested repeatedly by a given owner is counted once.
The host probe uses the candidate's CUDA sampling rules, including seed
42, five negative samples per positive on average, float32 periods, the
1/200 weight threshold, and skipped negatives matching either endpoint.
It visits every edge at each selected epoch. Epoch 0 has no positive updates.

| Balanced owners | Epoch 1, union | Epoch 100, positives only | Epoch 100, negatives only | Epoch 100, union | Epoch 199, union |
|---:|---:|---:|---:|---:|---:|
| 2 | 97.662% | 49.306% | 100% | 100% | 100% |
| 4 | 85.111% | 35.281% | 99.999% | 99.999% | 99.999% |
| 8 | 61.775% | 22.863% | 99.635% | 99.718% | 99.718% |

Epoch 100 had 8,987,078 positives and 44,927,480 valid negatives. At eight
owners the combined requests used 6,980,285 of 7,000,000 remote row copies.
Only positive samples can contribute a delta to a remote tail. Negatives
read sampled coordinates but update the local head alone. At eight owners the
positive samples targeted 1,600,420 distinct remote row copies. A sparse
return of one 32-bit ID and two 64-bit deltas per such copy would contain
32.01 MB, compared with 112 MB of logical dense two-axis delta payload.
These figures exclude packing, routing, synchronization and network overhead.

[Request counts and predictions](requests.csv) include both assignments.
For an owner with R possible remote rows, P distinct positive remote
targets and D negative draws, independent uniform draws would miss
(R − P) × (1 − 1/N)^D remote rows on average. A missing remote row cannot be
the local head or an already counted positive tail. The predicted and
replayed union fractions agreed within 0.020 percentage points across
all 18 cases. This replay estimates access patterns. It measures neither
GPU timings nor physical interconnect traffic, embedding quality or results
at 50M or 1B.

## Reproduce

Use a little-endian host, the matching fastEmbedR candidate and the
[prepared CSR fixture](../save-csr.R). The build extracts the measured
sampling and hash functions directly from the specified CUDA source for
ordinary C++ compilation. Compare the extracted header and input hashes
before interpreting a rerun.

```bash
# From this directory, with FASTEMBEDR and CSR set to absolute paths.
set -eu
ulimit -v 1572864
here=$PWD
(cd "$CSR" && sha256sum -c "$here/input.sha256")
out=$PWD/replay
./build.sh "$FASTEMBEDR" "$out"
diff -u source.sha256 "$out/source.sha256"
/usr/bin/time -v "$out/locality" "$CSR" 1000000 "$out/requests.csv" > "$out/partitions.csv"
diff -u requests.csv "$out/requests.csv"
diff -u <(cut -d, -f1-3,5- partitions.csv) <(cut -d, -f1-3,5- "$out/partitions.csv")
```

The single-worker run used GCC 11.4.0 on an Intel Core i7-13700, with a
1.5 GiB address-space limit. Peak RSS was 429,500 KiB. Reading and checking
the CSR took 1.26 s. Constructing the 12-pass plan for all three partition
counts took 2.76 s, excluding input and statistics. The complete host
experiment took 10.98 s. These are individual timings, sensitive to local
machine load.
