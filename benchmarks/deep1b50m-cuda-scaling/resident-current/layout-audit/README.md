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
