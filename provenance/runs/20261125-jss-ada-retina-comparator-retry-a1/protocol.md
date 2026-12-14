# Resident Macosko retina comparator rerun

The cohort fixes nine Ada cases, comprising fastEmbedR t-SNE and
fuzzy and binary UMAP at seeds 42, 43 and 44. It uses four bound
physical cores per case, the same all-row 44,808 × 50 input as the
earlier comparator, and the same single-call R settings. The base
R comparator, shared functions, parameter contract and process
measurement shell script have identical checksums to the previous
Ada cohort's copies. The new package build uses the same pinned
gpuinfo and fastEmbedR sources and adds the faissR HNSW retry.

The input preparation and fit use separate immutable source
identities. The rerun checks feature bytes, row labels, fixed
quality rows and the quality-affinity reference before each fit.
Before submitting the array, an Ada CPU allocation verifies the
new Singularity image checksum, internal source lock and CPU
package runtime. This cohort uses resident computation.

The wrapper records a 512-query sample from the one HNSW graph
actually built during the measured public call. It retains only
the selected IDs and calibration metadata. Its measured capture
time is included in the public call. Independent recall scoring
runs after the timed call using a precomputed reference. The
reference uses exact double-precision Euclidean search over all
44,808 rows. The new query set excludes the native 256-row pilot,
the previous Ada HNSW screen and the prior workstation validation
queries. The audit requires mean recall of at least 0.99 in each
256-query half. A miss preserves time and coordinates but remains
outside passing timing summaries. The independently timed public
call includes HNSW construction and search because the external
comparator scope includes neighbor computation.

The validator checks the executed CPU backend, call boundary,
quality fields, file identity, and every finite output row in the
compressed embedding. The result holds a whole-worker RSS reading
alongside elapsed time and available stage times. The full
embedding and labels stay on the benchmark machine.

## Replay

Use the [retina callback](../../../benchmarks/linux/jss-memory-aware-20261124/run-retina-hnsw-comparator.R)
in the same `common` directory as these four files from
[`benchmarks/linux/jss-review-validation/common`](../../../benchmarks/linux/jss-review-validation/common).

- `common.R`
- `run_r_comparator.R`
- `run_measured.sh`
- `workflow_parameter_contract.csv`

Place the three [launcher and validation files](../../../benchmarks/linux/jss-memory-aware-20261124)
named in [controls.sha256](controls/controls.sha256) beside that common
directory and place the stage controls there as well. Create an empty
`cases` directory. Verify all hashes, then submit from the staged
directory with a qualified image and the existing comparator input root.

```sh
sha256sum -c --strict controls.sha256
sbatch retry-ada-retina-comparators.sbatch /path/to/verified-image /path/to/inputs
```

The [reference generator](../../../benchmarks/linux/jss-memory-aware-20261124/make-retina-recall-reference.R)
recomputes the locked 512-query reference from the normalized float32
input and [query rows](controls/query-rows.csv). The supplied RDS
contains only these bounded exact neighbor IDs and their metadata.
The [comparator reporter](../../../benchmarks/linux/jss-memory-aware-20261124/report-ada-comparators.py)
reads same-call recall receipts and retains measured timing for
recall misses.

[Candidate patch and workstation validation](../20261125-jss-retina-hnsw-retry-linux-a1/manifest.md) ·
[Original failure records](../20261125-jss-ada-retina-tsne-hnsw-a3/manifest.md)
