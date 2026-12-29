# Figure 6 study, resident fuzzy UMAP on Deep1B 50M

We measured one complete fit per GPU count on RTX PRO 6000 Blackwell
Server Edition cards with eight host cores. Each call received the same
50 million rows and saved graph of 30 neighbors per row. The clock includes
duplicate handling, fuzzy graph construction, 25 CUDA spectral iterations,
200 optimization epochs and return of the coordinates. It excludes KNN
construction, file staging, export and quality scoring. These measurements
are separate from the 26 December comparison.

| GPUs | Full call (s) | Speedup vs 1 | Graph (s) | Spectral (s) | Optimization (s) | Other (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 54.379 | 1.00 | 6.622 | 5.159 | 33.323 | 9.275 |
| 2 | 33.187 | 1.64 | 4.034 | 3.646 | 18.274 | 7.233 |
| 4 | 23.367 | 2.33 | 2.995 | 3.006 | 10.790 | 6.575 |
| 8 | 22.647 | 2.40 | 2.661 | 3.945 | 6.856 | 9.186 |

Other time is the difference between the full call and the three native
stage timers. It includes input checks, repair, setup and returning the
layout. One GPU used CPU exact search to repair 17,309 rows with zero
distances. On multiple GPUs, CUDA first screened the candidates and the CPU
verified the survivors. Both routes repaired the same rows. Consequently,
the first doubling measures a change in work distribution as well as a
change in card count. GPU placement varied between allocations.

## Memory and computation

| GPUs | Peak RSS (GiB) | Largest card peak (GiB) | Simultaneous VRAM (GiB) | Mean GPU activity (%) | Process reads (bytes) | Process writes (bytes) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.62 | 68.53 | 68.53 | 77.0 | 0 | 3,575,808 |
| 2 | 31.32 | 35.45 | 70.89 | 69.7 | 917,504 | 13,078,528 |
| 4 | 32.82 | 18.52 | 73.91 | 57.2 | 1,609,728 | 13,082,624 |
| 8 | 35.77 | 10.05 | 80.10 | 36.9 | 9,216,000 | 13,082,624 |

RSS and VRAM are sampled peaks. GPU activity averages the per-card means
during the public call. No extra temporary files were observed during a fit.
The process I/O counters exclude the previously staged input and the later
coordinate export.

### Graph construction

| GPUs | Records sent between GPUs | Total received (GB) | Most received by one GPU (GB) |
|---:|---:|---:|---:|
| 1 | 0 | 0.0000 | 0.0000 |
| 2 | 749,925,359 | 8.9991 | 4.5019 |
| 4 | 1,124,907,358 | 13.4989 | 3.3798 |
| 8 | 1,312,411,958 | 15.7489 | 1.9729 |

Each GPU counts the records it receives from other GPUs while building
the fuzzy graph. Each record carries a 64-bit key and a 32-bit weight.
The totals count each transfer once at its destination and exclude local
copies. From four to eight GPUs, the total grew by 2.25 GB while the
largest share received by any one GPU fell by 1.41 GB. These figures
describe the data requested by the algorithm in decimal GB. Physical
link traffic and bandwidth were not measured.

### Optimization

| GPUs | Local edge work and updates (s) | Coordinate exchange (s) | Collective input per card (GB) | Min visits per card (billions) | Max visits per card (billions) |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.071 | 0.000 | 0.0 | 518.36 | 518.36 |
| 2 | 16.557 | 1.462 | 40.0 | 259.12 | 259.25 |
| 4 | 8.300 | 2.231 | 20.0 | 129.54 | 129.69 |
| 8 | 4.194 | 2.405 | 10.0 | 64.75 | 64.87 |

The optimizer records the maximum time per phase across cards.
The exchange column measures the collective that makes the updated
coordinates available to all cards. Its input size is the logical
contribution per card. Actual interconnect traffic was not measured.
Visits count edges considered across epochs. An edge need not be due for
an update on every visit.

The eight-GPU call took 0.720 seconds less than the four-GPU call
(3.1%). Graph construction and optimization saved 4.27 seconds together.
Spectral initialization took 0.94 seconds longer and the rest of the
call took 2.61 seconds longer. The four-card run used a single CPU
socket, while eight cards spanned both sockets. With one observation
per width, the small difference may reflect run-to-run variability.

## Accuracy and limitations

All fits produced the same 50 million finite coordinate pairs, byte for
byte. At neighborhood size 30 the common 2,000-row panel yielded
trustworthiness 0.81375, continuity 0.83244 and neighborhood preservation
22.968%. A separate test searched all 50 million output rows for each of
128 queries. Only 8 of 3,840 original nearest-neighbor links were recovered in
two dimensions. These two protocols use different candidate populations.
The layout retained 300 points on its coordinate limits, including 123
at corners. Reproducibility across GPU counts does not resolve those
boundary effects or establish equivalent quality to RAPIDS cuML.

## Reproduction

Use [the resident input checks](resident-common.R) and
[the public UMAP timing function](embeddings.R) in a fresh R process for
each GPU count. Use the same ordered float32 features and supplied KNN
object as the resident study. Here `g` is the number of visible GPUs.

```r
source("resident-common.R")
source("embeddings.R")
out <- benchmark_embedding("umap", x, graph, seq_len(g) - 1L,
                           workers = 8L, seed = 42L)
stopifnot(isTRUE(out$config$spectral_n_iter == 25L),
          isTRUE(out$config$n_epochs == 200L),
          all(is.finite(out$layout)))

build <- out$config$graph_build
received <- as.double(build$cross_owner_records_via_cuda)
stopifnot(build$routing == (if (g == 1L) "cuda_local" else "cuda_exchange"),
          length(received) == g, all(is.finite(received)),
          all(received >= 0), all(received == floor(received)))
c(records = sum(received), total_bytes = 12 * sum(received),
  max_receiver_bytes = 12 * max(received))
```

The [layout checker](layout-audit/) scores the saved coordinates separately.
The hashes below identify the measured development build and observations.
The UMAP changes were isolated in
[faissR d29511b](https://github.com/tkcaccia/faissR/commit/d29511bf5ebbe85c63b26a2d39ddc6d52380e1cf)
and [fastEmbedR c802ce1](https://github.com/tkcaccia/fastEmbedR/commit/c802ce11c2c833e3322554d38e25d8efb64eea06).
The release build retained the subsequent CUDA device-selection correction.
It reproduced the 1M and 10M control coordinates on one RTX 5060 Ti.
The 50M timings above refer to the development build.

- Build archive SHA-256 `493691cc2c6f39d853c723ab52e7877cf298e3a2760974e892c6d8d12a147b4d`
- Features SHA-256 `31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890`
- Saved graph SHA-256 `372c42ffaf7f28fb18dbdd9a3a0af3cc5253d965243e9403e62ee26e1869a3b7`
- Layout SHA-256 `88b90add13069c999c3194e4bb7357c163aac999a0d23a4a5e401022aefb16aa`

The worker archive contains the code submitted for that GPU count.
The worker manifest (`worker.sha256`) lists the checksums of the 17 files
inside it. The observations archive contains the records returned by the job,
including a copy of that manifest.

| GPUs | File | SHA-256 |
|---:|---|---|
| 1 | Worker archive | `a0004251c86fa04600dd3b95ae89880ffc8ce4e5649cac55919954a57f478e78` |
| 1 | Worker manifest | `c6f7cb91375a4db0daaa679724dcd20388bff0cfabac5cb86552a11d0b4d2f13` |
| 1 | Observations archive | `26a25d69cbabe844c3ec3bac74ad2eda0e8376cc2266232447f6fc6c3a8736dd` |
| 2 | Worker archive | `6f12de5b247f04b75fb20993c711c08c12fb8fb45bc0fc282647e72fc6c625b1` |
| 2 | Worker manifest | `8af8eeb6273fd1d7db26ed5b69ab8903e4fca7f20faeb9514c8e571924d24578` |
| 2 | Observations archive | `97c85a033b25f15df1bab68a6920e048199d6072ccae931ba6d93547c4c9060e` |
| 4 | Worker archive | `ae5230e14f407536a348b89d159ff3362ba0a5b3d041b1ae0caaf741cf485586` |
| 4 | Worker manifest | `90588b621c19beb1f9d1f4a66a1ee94cae6d554fef9aa6248c3e27558382cc17` |
| 4 | Observations archive | `4fd42c632ea1f1093bbf4531d62d2614c359b66ab375bbb56d757724bc1a4c2c` |
| 8 | Worker archive | `78212f3d190924f3fc6aa8338cdf326accf661cb4d35a6130318d1a258bdeabf` |
| 8 | Worker manifest | `420a2a1225b782fde9f848fbfdb8ca553c299076ecaa2a9e4033ab21cc8408a4` |
| 8 | Observations archive | `fb884800a38119875eb26691c5fca69b19aa75216f48e9af19bf4d30c8b51892` |
