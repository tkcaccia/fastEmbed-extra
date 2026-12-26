# Scheduling reciprocal edges in file-backed CUDA UMAP

We compared two builds of [fastEmbedR 63b49e2](https://github.com/tkcaccia/fastEmbedR/commit/63b49e245d0db4e2f697305c1a62ca8bfe5ed31d)
on a GeForce RTX 5060 Ti. Both used the same compressed reciprocal graph
representation. The [test control](disable-schedule-for-test.patch) disables
the scheduling decision. No other executable line in the package differs.
This isolates the effect of grouping graph pairs by the epochs in which
they can contribute. Repeated graph transfers fell by 90.5%,
and the sum of the measured stage times fell by 13.7%.

## Deep1B 50M results

| Stage or resource | Unscheduled | Scheduled |
|---|---:|---:|
| Open and check saved neighbors, s | 27.58 | 25.43 |
| Fuzzy graph, s | 110.60 | 95.21 |
| Spectral initialization, s | 143.03 | 150.48 |
| Optimize and save coordinates, s | 421.66 | 335.38 |
| Total from saved neighbors, s | 703.41 | 607.03 |
| Peak process RAM, GiB | 10.75 | 10.75 |
| Peak whole-card VRAM, GiB | 4.89 | 4.89 |
| Peak additional disk space, GiB | 11.17 | 16.21 |
| Graph uploads during optimization, GB | 1,734.25 | 165.56 |
| Physical reads, GB | 27.09 | 23.71 |
| Physical writes, GB | 23.61 | 29.50 |

Each column represents one run. Each fit opened the same rank-30
file-backed neighbors and built its own fuzzy graph and spectral start.
The clocks exclude neighbor search, program startup and independent audits.
Spectral initialization used 50 CUDA steps. Both fits used two dimensions,
seed 42, eight CPU workers, five negative samples and 200 epochs.

The preparation budget was 12.8 GiB of RAM and 4.625 GiB of GPU workspace.
We allowed 1.5 GiB separately for CUDA and display overhead. The sampled
whole-card peak includes these allocations. During optimization both
builds had a 2.832 GiB GPU workspace. To match graph cache coverage,
the controller reserved 3.379 GiB of RAM for the control and 3.580 GiB
for the scheduled build, allowing for the scheduling table and reserve.
The CPU and GPU caches together held 42.98% and
43.21% of graph pairs, respectively.
The spectral reader could cache the pairs in RAM. Physical disk traffic
also depends on the operating system cache. Extrapolating elapsed time
from this test to a billion rows would therefore be unreliable.

The two graphs, spectral layouts and final layouts were byte-identical.
Every output pair was finite. Within the same 2,000-row panel, trustworthiness
and continuity at 30 were 0.8167 and 0.8400 and neighbor preservation was
23.07%. Searching the full layout for the same queries recovered 360 of
60,000 saved input neighbors. These measures have different reference
populations. Neither is the recall of the original neighbor search.

An earlier control was built before a refactoring of the reader and took
696.23 seconds. The table uses a new control with a verified single
executable difference. The [two-card study](README.md) used another
saved graph and is a separate experiment.

## Reproduce the contrast

Build two copies of the specified revision against the same CUDA, NCCL
and R libraries. Apply the patch to the test copy only. The measured runs
use faissR 0.1.3 and fastEmbedR 0.2. Use an identical GPU and CPU mask for
each command, expose only the selected GPU and set OpenMP to eight workers
and BLAS to one. Use a fresh output directory. The script uses internal
stages of this revision to set equal graph cache targets. It does not
change the public API.

```sh
git -C "$control_source" apply --check "$PWD/disable-schedule-for-test.patch"
git -C "$control_source" apply "$PWD/disable-schedule-for-test.patch"
R CMD INSTALL -l "$control_library" "$control_source"
R CMD INSTALL -l "$release_library" "$release_source"
R_LIBS="$control_library" Rscript --vanilla check-scheduling.R control "$knn_prefix" control
R_LIBS="$release_library" Rscript --vanilla check-scheduling.R scheduled "$knn_prefix" scheduled
for file in fuzzy.offsets.u64 fuzzy.tiles.u64 fuzzy.pairs.u64 fuzzy.spectral.f32 xy.f32; do
  cmp "control/$file" "scheduled/$file" || exit 1
done
```

The script condenses preparation and optimization into one process for
replay. The measured study used separate monitored processes for the two
stages and verified all files between them. Use the [resource monitor](../compute-qualification/monitor.py)
and sample allocated blocks in the private output directory when recording
peak memory and disk use. The summary records optimizer graph traffic in
bytes. Measure physical I/O separately from the process I/O counters.
The timing rule for adoption required a speedup over 1.10 for optimization,
for the fit after input validation and for all stages combined, with a
cache coverage difference of at most one percentage point and identical
coordinates.

| File | SHA-256 |
|---|---|
| Neighbor IDs | `f597cbc89a0e0c1059d7bb467ad50ae49c98d76a897dee10b69249b814704027` |
| Euclidean distances | `0e94defca316e563209606a4f2fd5a7e7035a0cf487ef67bd8799e93b658cc06` |
| Spectral coordinates | `9fc69b3a62dd0a3f700d110bac564e79e2333d65977e0edee25525e4088fa9bd` |
| Final coordinates | `f23e2ea678785ac7fc1817a54697893c5fdbc058e5c5b08517b6725e723a56cb` |
