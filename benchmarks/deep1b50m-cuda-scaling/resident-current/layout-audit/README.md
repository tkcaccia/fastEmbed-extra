# Exact neighbors in a saved 2D layout

Use this independent CPU check **after** the timed fit. For each query,
it searches the full layout for the nearest 30 other rows. Compare each
returned list with the exact input-space neighbors of the same query to
measure neighborhood preservation. The program does not build the input
graph, run an embedding or set a quality threshold.

## Build and test

Use CMake 3.16 or later, a C++17 compiler, Boost headers and OpenSSL
development files (libcrypto 1.1 or later). The synthetic tests use the
Python 3.8+ standard library. No GPU, R installation or dataset is needed.
Run these commands in this directory on a little-endian host.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
(cd build && ctest -C Release --output-on-failure)
```

For nonstandard installations pass `-DBOOST_INCLUDE_DIR=...` and
`-DOPENSSL_ROOT_DIR=...` when configuring. To build without the tests,
add `-DBUILD_TESTING=OFF`. Multi-configuration generators can place the
executable in `build/Release`.

## Check a layout

```sh
build/querygrid layout.f32 queries.i32 neighbors.i32 50000000 > audit.json
```

All binary files are little-endian and have no header.

- **Layout** contains interleaved IEEE float32 coordinates in original
  row order, `x1, y1, x2, y2, ...`. Use the export in [measure.R](../measure.R).
  The optional final argument checks the row count. The supported range
  is 31 through 2,147,483,647 rows.
- **Queries** contains 1 to 16,384 distinct one-based signed int32 row IDs.
  Use the same file for all layouts in a paired comparison.
- **Output** contains 30 one-based signed int32 IDs per query, concatenated
  in query-file order. The query itself is excluded. Other points at the
  same position are eligible. Equal distances are ordered by row ID.

Use a new output path and accept only exit code zero. Check the layout and
query SHA-256 digests in the JSON summary against the intended inputs.
The summary also reports the output digest, the number of ties between
ranks 30 and 31, and the number of queries with a coincident neighbor.
For larger panels, split a unique query list into consecutive batches of
at most 16,384 IDs. Keep separate summaries, check the same layout digest
for each batch, then concatenate the neighbor files in batch order.

## Accuracy and memory

The checker streams rows in blocks and keeps 31 candidates per query. It
certifies the nearest 31 within a grid neighborhood when points outside
cannot tie or improve the result. Unresolved queries use a wider grid,
then an exhaustive scan if needed. Every pass checks the full layout
digest. RAM scales with the query count and block size.

The fast distance comparison uses binary64. For close calls, the checker
compares exact squared distances in integer units of 2⁻²⁹⁸. The tests use
an independent exhaustive integer sort, including coincident points,
extreme coordinates and a case where binary64 alone would reverse the
order at the cutoff.

## All-row retention of a supplied graph

The optional `retain` executable answers a different question from the
query test. For every source row, how many of the links in the graph used
by the embedding are still among that row's closest neighbors in 2D?
This avoids estimating graph retention from a small query sample.
The input graph can be approximate or repaired. The result measures
agreement with that graph, not the accuracy of the original KNN search.

```sh
build/retain layout.f32 graph.u32 8 > retention.json
```

Supply the saved layout as interleaved little-endian binary32 x and y
coordinates. Supply exactly 30 little-endian one-based uint32 neighbor
IDs per row in their original slot order. Each row must have 30 distinct
IDs other than itself. Use the IDs after any repairs made by the fit.
The last argument limits CPU workers to 1–8. Without OpenMP the tool
uses one worker. It supports 31 to 50 million rows. That limit applies
only to this independent resident benchmark checker.

For example, if `ids` is the final R integer matrix of one-based graph
IDs and `xy` is a numeric matrix containing the saved coordinates, the
following exports both in row order. Do this outside all benchmark timers.
The inputs must have the same row ordering. Preserve the original binary
layout if it is already available.

```r
write_rows <- function(x, path) {
  con <- file(path, open = "wb")
  on.exit(close(con))
  for (lo in seq.int(1L, nrow(x), by = 65536L)) {
    hi <- min(nrow(x), lo + 65535L)
    writeBin(as.vector(t(x[lo:hi, , drop = FALSE])), con,
             size = 4L, endian = "little")
  }
}
stopifnot(is.matrix(ids), is.integer(ids), ncol(ids) == 30L,
          is.matrix(xy), is.double(xy), ncol(xy) == 2L,
          nrow(ids) == nrow(xy), nrow(ids) >= 31, nrow(ids) <= 5e7)
write_rows(ids, "graph.u32")
write_rows(xy, "layout.f32")
```

The checker holds the graph, layout, spatial index and two short summaries
per row in RAM. At 50 million rows these arrays require approximately
7.3 GB in total, before runtime overhead. A balanced spatial tree rules
out distant graph links using an upper bound on the distance to the
30th neighbor. For each remaining link, it counts closer points across
the **whole** layout. It stops as soon as 30 points precede the target.
The distance comparison uses the same exact tie rule as `querygrid`.
Coincident rows with different IDs remain eligible. Very large groups
of identical coordinates may make this exact search slower.

Use the JSON only after a successful exit and after checking the layout
and graph digests. Divide `overlap5`, `overlap10` and `overlap30` by
the product of the row count and the corresponding neighborhood size.
For example, `overlap10` counts the intersection of the first ten graph
slots with the ten closest other rows in 2D. The `zero` field counts
rows with no matches at 30. No auxiliary neighbor file is needed.

The mask hash covers a little-endian uint32 per source row in row
order. Bit zero denotes a retained first slot at 30, and bit 29 a
retained last slot. The scales hash covers one byte per row with the
overlap at five in the high nibble and the overlap at ten in the low
nibble. The tests independently compute these hashes by sorting exact
integer distances on small examples, including ties and extreme values.
