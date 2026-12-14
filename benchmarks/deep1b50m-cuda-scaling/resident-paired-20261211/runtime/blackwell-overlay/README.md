# Reusable Blackwell native package overlay

The build uses the independently verified H200 runtime as its R dependency
environment. It installs the exact compiler lock and rebuilds gpuinfo, faissR,
and fastEmbedR. The CUDA packages compile native `sm_120` kernels, and the
build checks NCCL and compact CAGRA support. The package trees, dependency
receipts, and hashes are the published payload. A small write and independent
API readback must succeed before the job starts compilation.

The H200 dependency runtime is pinned to job `6b1bb6377e960a4a6337ea36`
and raw archive SHA-256
`094500315b1fdc6aa8a39ff238990b255957873ad7bc87f0051fea83851e35d8`.
The consumer verifies this identity, checks the original libraries, installs
the overlay, and verifies the new library checksums. It assembles the combined
archive locally for the existing Figure 4 driver. The three source commits
and the CUDA image are the same as the H200 build.

The CPU-xl spec has a 15-minute limit and a guarded ceiling of USD 0.2833.
A local round trip matched all 98 files of the existing native package trees
byte for byte. Its compressed archive was 7,845,952 bytes in two parts.
The seven offline fixtures also tested acknowledgement, corruption, archive
traversal, incorrect dependency identity, and unrelated-package preservation.

The exported source and consumer capsules were uploaded to the private
runner bucket at `figure4-resident-paired-20261211/overlay-capsule-e3931f65020a/`.
Both SHA-256 values were independently verified through the API. The CPU
and GPU runtime proof requires a clean terminal build receipt.

## Verified Blackwell build

CPU job `6b1bbc381d2c2e31c0b5ec09` completed. Authenticated readback verified
both archive parts and the installed library digests. Its 8,098,411-byte
package archive has SHA-256
`7fd69bfce87c8abbb1bef288401597372494a00763043f9de4e8cbb52275acf9`.
The receipt is present under the private runner-bucket publication prefix
`figure4-resident-paired-20261211/blackwell-overlay-e3931f65020a/`.

I independently inspected the exact received ELF binaries using CUDA 13
`/usr/local/cuda-13.0/bin/cuobjdump`. faissR contains two native `sm_120`
CUDA binaries and fastEmbedR contains three. KNN and embedding timings come from the separate GPU benchmark jobs.

The GPU consumer capsule is `overlay-capsule-e3931f65020a/consumer.tar`
in the same campaign prefix. Its SHA-256 is
`4ae550966e1c01e63a91f0d90da30c4784e03696615c44d77486ef8e3ee3b3bb`.
After verifying and extracting it, pass its extraction directory, the
mounted H200 runtime directory, the mounted Blackwell overlay directory, and
a fresh local output directory to `prepare-runtime.sh`. The existing
Figure 4 driver accepts the local output directory as its runtime input.
