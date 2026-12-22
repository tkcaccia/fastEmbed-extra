# Reproducibility

> Historical document from the [package archive](README.md). Statements
> about package versions, software interfaces and results refer to that time.

## Reproducibility Bundle

The manifest records:

- exact Git commit hash;
- `git describe --tags --always --dirty`;
- release tag and archival DOI fields;
- benchmark command lines;
- random seed, k, perplexity, timeout, and thread count;
- R version, package versions, and `sessionInfo()`;
- resolved `R CMD config` values for `CC`, `CFLAGS`, `CXX17`,
  `CXX17FLAGS`, `CPPFLAGS`, `LDFLAGS`, and `SHLIB_CXX17LD`;
- C/C++ compiler, Xcode, and Metal compiler versions where available;
- the generated package `src/Makevars` and compiler-related environment
  variables;
- hardware information from `Sys.info()`, `lscpu`, `free -h`, and
  `nvidia-smi` where available;
- CUDA information from `nvcc --version`, `CUDA_HOME`, `CUDAHOSTCXX`,
  `FASTEMBEDR_CUDA_ARCH`, `FASTEMBEDR_CUDA_FLAGS`, `LD_LIBRARY_PATH`, and
  fastEmbedR native-backend probes;
- directly linked cuVS availability recorded by fastEmbedR;
- paths to the benchmark driver and wrapper scripts.

Release-locked runs additionally require the reviewed package tag and commit,
source-archive SHA-256, benchmark commit, container SHA-256, and permanent
result-archive DOI. The benchmark refuses an enforced release lock when any of
these fields is empty or when the installed package binary has the wrong
SHA-256. The final gate also rejects a successful comparator whose exact
version, Git commit, or executable checksum was not captured.

Each dataset has one deterministic stratified quality sample. Its one-based
row identifiers are written as both RDS and CSV in `fastEmbedR-input`, and the
CSV path and SHA-256 are copied into every result row. The same rows are reused
for all methods, backends, timing repetitions, and embedding seeds.

CUDA timing stops only after the native call or direct Python fit has
synchronized its device stream. GPU memory is sampled every 0.1 seconds with
`nvidia-smi`. The monitor records device-wide memory immediately before the
isolated worker starts, the observed device-wide peak, and their nonnegative
difference. This subtraction removes the measured allocator/runtime baseline
but cannot attribute allocations made by another process, so publication GPU
jobs request an exclusive device and retain all three values.

## Compiler Comparability

The package inherits optimization flags from R and adds only `-pthread` to the
portable C++ core. Benchmark reports must therefore include the resolved
compiler configuration, not only the package version. In particular, results
from a Conda R/GCC toolchain and a system R/GCC toolchain are not treated as a
controlled algorithm comparison even when they run on the same physical CPU.

The package does not require or recommend global `-march=native`,
`-ffast-math`, or `-O3`. CUDA deployment architectures are recorded
separately because package kernels and linked cuVS/RAFT libraries must
all support the target GPU.

## Seeds

The manuscript benchmark default seed is `4`. The small reference validation
also uses seed `4`. The GitHub MNIST example records its seed in the output
CSV and plot metadata.
