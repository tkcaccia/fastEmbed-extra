"""Compile and run the CPU diagnostic from a specific package source snapshot."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]) / "src"
fixture = here / "host.cpp"
if sys.argv[2:] == ["--local-updates"]:
    fixture = here.parents[2] / "quality-matched" / "local-updates" / "test-arithmetic.cpp"
    sys.argv.pop()
def source(name):
    data = (src / name).read_bytes()
    print(name, hashlib.sha256(data).hexdigest(), flush=True)
    return data.decode()

cuda = source("embedding_cuda_kernels.cpp")
bridge = source("embedding_cuda_bridge.cpp")
host = source("fast_knn_umap.cpp")

def extract(text, begin, end="\n}"):
    if text.count(begin) != 1:
        raise RuntimeError(f"unexpected source at {begin}")
    start = text.index(begin)
    return text[start:text.index(end, start) + len(end)] + "\n"

pieces = [extract(cuda, "struct EmbedParams {", "\n};"),
          extract(host, "std::pair<double, double> find_ab_params(")]
for name in ("unsigned int mix_uint", "unsigned int deterministic_vertex",
             "float clip4", "float fast_positive_pow", "float attractive_coeff",
             "float repulsive_coeff", "int\npositive_samples_this_epoch_umap_schedule",
             "int\nnegative_samples_this_epoch_umap_schedule"):
    pieces.append(extract(cuda, "static __device__ __forceinline__ " + name + "("))
pieces += [
    extract(cuda, "[[maybe_unused]] static __device__ __forceinline__ void add_umap_delta("),
    extract(cuda, "template <int Dimensions, typename Delta>\n"
                  "__device__ __forceinline__ void embed_epoch_delta_edge("),
    extract(cuda, "template <int Dimensions>\n"
                  "__global__ void apply_fixed_delta_layout_kernel(")
    .replace("static_cast<int>(blockIdx.x * blockDim.x +\n    threadIdx.x)", "host_row")
    .replace("double scale) {", "double scale, int host_row) {"),
    "double scale_for(std::size_t nnz, int n_epochs, int negative_sample_rate,"
    "double learning_rate) {\n" + extract(bridge,
        "  const double contributions = static_cast<double>(nnz) *",
        "std::min(scale_limit, std::ldexp(1.0, 24)))));")
    .replace("Rcpp::stop", "throw std::runtime_error") + "  return delta_scale;\n}\n"
]
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "production.h").write_text("".join(pieces))
    exe = tmp / "probe"
    subprocess.run(["g++", "-O3", "-march=native", "-ffp-contract=fast", "-fopenmp",
                    "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-I", str(tmp), str(fixture), "-o", str(exe)], check=True)
    subprocess.run([str(exe), *sys.argv[2:]], check=True)
