# Section 6.5 integrated eight-GPU RAPIDS workflow

This experiment measures one resident RAPIDS cuML UMAP fit, including
neighbor search. It uses the same raw vectors as
[Figure 6](../../../manuscript/jss/replication/figure6-current/README.md).
The article discusses the [integrated result](RESULTS.md) in the text.
The figure shows separate search and embedding measurements.

## Matching the experiment

Use one allocation of eight RTX PRO 6000 Blackwell GPUs, eight physical CPU
cores, the original RAPIDS 26.12 image digest and the first 50 million rows
of the 96-dimensional stride-ten Deep1B source. Verify the source prefix
and the supplied seed-42 starting layout against their original SHA-256
digests. The script keeps the input in host RAM and passes a dense float32
matrix to a single call of `fit_transform`. The optional local fixture
checks the API on 262,144 rows and has no role in reported timings.

In line with [NVIDIA's multi-GPU algorithm][nvidia], `device_ids="all"`
distributes neighbor construction. Explicit NN-descent avoids the exhaustive
search selected by this cuML release when using a seed with automatic
algorithm selection. The build uses 32 clusters, overlap 4, degree 64,
intermediate degree 128, up to 20 iterations and threshold 0.0001.
NN-descent can vary even with a seed. Each search requests 31 entries
including the self slot. The optimizer uses the December 11 cuML settings,
two output dimensions and 200 epochs.

The clock begins with loading the saved starting coordinates and includes
model construction, internal KNN, the fuzzy graph, optimization, return of
the layout and final synchronization. Report input staging, start creation
and audits separately. No precomputed KNN, PCA or spectral initialization
enters the integrated call. The callback records progress without copying
points. The preprocessing callback separates two observation windows. It
does not constitute a synchronized KNN-only measurement. The comparison
uses historical sums of KNN and UMAP times, with the larger of each pair
of measured memory peaks. Those separate workers omitted graph export and
timed graph reimport.

The external monitor samples worker RSS, GPU utilization and simultaneous
device memory at approximately one-second intervals. All eight devices must
show activity in at least two samples during preparation. Layout activity
is reported separately. Check the complete float32 layout, fuzzy weights,
and exact within-sample trustworthiness and neighbor preservation at 30
on the same 2,000 evaluation rows. The internal directed KNN is unavailable
in this API. Fuzzy edges cannot establish its recall. One run at eight
GPUs does not establish a scaling curve.

## Reproduction and audit

The scripts read the frozen assets from `../resident-paired-20261211/`.
The archived launcher is tied to the original account, private input and
output mounts, and original job identifier. It rejects duplicate submissions.
For a new deployment, use your own account, mounts and unique job identifier.
Use Python 3.10 or later and the Hugging Face Hub client with Jobs and
bucket support. Run `python -B test_integrated.py` and `python -B compare.py`
to check the monitor and recover the original timings offline. Run
`python -B launch.py --out /path/to/private-review --minutes 45 --max-usd 17.24`
to check the private input and output buckets, price, balance, and absence
of duplicate allocations. This is a dry run. The alternative 35-minute
review uses a USD 13.58 ceiling.

Only after separate spending approval, repeat the approved review command
with `--submit`. The server timeout bounds the compute interval and the
budget check allows two more billed minutes. The launcher never retries.
It passes no credentials to the job. Retrieve the private result directory,
verify a successful provider exit, and run `python -B compare.py /path/to/results`
to verify the layout hash and recalculate the resource summaries. Keep
credentials, command payloads, feature vectors and layouts out of Git.

[nvidia]: https://developer.nvidia.com/blog/run-massive-scale-umap-in-minutes-using-multiple-gpus-without-losing-accuracy/

For an independent local verification, run the following after the complete
outputs have been copied back. Use the 50M stride-ten file with its own
eight-byte header. This step reads the file in blocks, compares its payload
digest with the remote input digest, checks both coordinates of every row,
and verifies the saved evaluation sample. It uses direct squared distances
and re-ranks the 2,000 evaluation points without importing the cloud scorer.

```sh
python3 -B verify_scores.py "$STRIDE10_FBIN" "$OUTPUT"
```

Once `compare.py` accepts the run, `python3 -B activity.py "$OUTPUT"`
summarizes how often several GPUs were busy in the same sampling interval.
A GPU counts as active when its utilization reading exceeds zero. These
readings cover short intervals and can miss brief kernels. They do not
prove exact kernel overlap or measure the fraction of peak FLOPs.
The callback boundaries separate observation windows, not synchronized
measurements of KNN or optimization in isolation.

The [observations](RESULTS.md) retain the historical and new timings
separately. Reproduce the activity timeline with
`python3 -B plot_activity.py "$OUTPUT" activity.png` after the checks above.
