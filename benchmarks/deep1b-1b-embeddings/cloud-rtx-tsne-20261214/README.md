# Article Table 2 · File-backed CUDA t-SNE on Deep1B 1B

This fit used one NVIDIA RTX PRO 6000 Blackwell Server Edition on Hugging Face.
It processed one billion observations from the saved rank-30 neighbor IDs and
the saved normalized float32 PCA start. It ran 250 early-exaggeration and
500 ordinary iterations from iteration zero. The graph incorporates two
distinct-vector links for each of 599,739 duplicate-only rows.
[Fit and verification record](billion-cloud-tsne-compact.json)
· [Repair recipe](../prepare-paired-repairs.R)
· [Provider job](https://huggingface.co/jobs/tkcaccia/6b1fbd4f83f78225c4a5b975)

Native fitting and coordinate output took 7,699.36 s. The monitored
fitting process took 7,712.50 s. The 941.19 s for staging the saved inputs
is separate. Peak RAM was 112.17 GiB of process RSS. Peak sampled device
memory was 75.96 GiB. The fit's local working files peaked at 134.66 GiB,
including staged inputs. Physical process I/O counters recorded 128.00 GB
read and 7.97 GB written during the fit. The separate cold scratch probe
measured 8.67 to 9.38 GiB/s.

The independent coordinate audit verified all one billion pairs and
matched the worker's layout SHA-256. On the same 2,048 observations as
the Ada layouts, exact ranks within that panel gave 0.859125
trustworthiness and 0.265430 neighbor preservation at 30.

## Recompute from the verified inputs

Install the three revisions recorded under `source` in the fit record
in a CUDA-enabled R library with cuVS and `jsonlite`. The original
CUDA runtime was built against AMD64 RAPIDS base image
`dd61559021e5e843c421c787aefdeaca130c1e815d4a9b2267b61e3705e47707`.
Use a scratch device that can hold the 120 GB ID file, 8 GB PCA start,
8 GB output, and its audit and fit workspace. The original allocation
had a 256 GB host RAM limit and one GPU with 96 GB of device memory.

Place the audited precomputed files in an input directory with names
`graph.indices.u32` and `start.f32`. The ID file contains one billion
rows of 30 little-endian uint32 IDs. The PCA start contains two
little-endian float32 coordinates per row. Both retain the original
Deep1B row order. The publisher's input hashes are in
`INPUT_SHA256SUMS`. Large payloads and cloud credentials stay in the
private storage used for the benchmark.

```sh
case_dir="$PWD"
cd "$INPUT_DIR"
sha256sum --strict -c "$case_dir/INPUT_SHA256SUMS"
cd "$case_dir"
mkdir "$OUTPUT_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export FASTEMBEDR_TSNE_FFT_GRID=1024
Rscript --vanilla fit.R full "$INPUT_DIR" "$OUTPUT_DIR" \
    255384915968 81604378624 "$GPU_UUID"
```

Set `INPUT_DIR` and `OUTPUT_DIR` to absolute paths. Set `GPU_UUID` to
the UUID of the single assigned card. The command uses the recorded
255,384,915,968-byte available RAM value and 76 GiB VRAM cap. The R
entry point is the exact measured fit. It checks the selected CUDA
device, mapped graph access, complete schedule, and output extent.
The outer Hugging Face transfer, cold scratch check, and monitoring
are timed outside this R command.

Use the [full-layout audit and scoring recipe](../quality-panel/README.md)
to verify and score the completed output. A fit from different inputs
or a different runtime should get its own receipt. Figure 1 uses the
resident CPU layouts and their own receipts.
