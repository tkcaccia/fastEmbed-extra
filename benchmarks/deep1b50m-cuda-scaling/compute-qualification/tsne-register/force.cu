// Standalone timing and arithmetic test. Never linked into the package.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "production-attraction.cuh"

using std::size_t;

void mark(const char* text) {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  std::cout << text << " " << std::fixed << std::setprecision(6)
    << std::chrono::duration<double>(now).count() << std::defaultfloat
    << std::endl;
}

__global__ void grouped_attraction(const int* ids, const float* y,
    float* gradient, int count, int k, int first, float exaggeration,
    float uniform) {
  const auto row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  const auto source = size_t(2) * (first + row);
  const float x0 = y[source], y0 = y[source + 1];
  float sx = 0.f, sy = 0.f;
  for (int j = 0; j < k; ++j) {
    const int id = ids[size_t(j) * count + row];
    const auto target = size_t(2) * id;
    const float dx = x0 - y[target], dy = y0 - y[target + 1];
    const float q = 1.f / (1.f + dx * dx + dy * dy);
    const float c = exaggeration * uniform * q;
    const float gx = c * dx, gy = c * dy;
    sx += gx;
    sy += gy;
    atomicAdd(gradient + target, -gx);
    atomicAdd(gradient + target + 1, -gy);
  }
  atomicAdd(gradient + source, sx);
  atomicAdd(gradient + source + 1, sy);
}

void check(cudaError_t err) {
  if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
template <class T> struct Device {
  T* p = nullptr;
  explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
  void copy(const std::vector<T>& x) {
    check(cudaMemcpy(p, x.data(), x.size() * sizeof(T),
      cudaMemcpyHostToDevice));
  }
  ~Device() { cudaFree(p); }
};

// Convert fixed-width row-major files in bounded strips. Each shard keeps
// the column-major order expected by the production resident CUDA kernel.
void upload_ids(const char* path, int n, int k, int base, const int* offset,
    int shards, int* device) {
  std::ifstream file(path, std::ios::binary);
  constexpr int tile = 65536;
  std::vector<std::uint32_t> raw(size_t(tile)*k);
  std::vector<int> columns(size_t(tile)*k);
  for (int r = 0; r < shards; r++) {
    const int first = offset[r], rows = offset[r+1] - first;
    for (int begin = 0; begin < rows; begin += tile) {
      const int count = std::min(tile, rows - begin);
      if (!file.read(reinterpret_cast<char*>(raw.data()),
            size_t(count)*k*sizeof(std::uint32_t)))
        throw std::runtime_error("short KNN input");
      for (int i = 0; i < count; i++) {
        for (int j = 0; j < k; j++) {
          const auto value = raw[size_t(i)*k + j];
          if (value < std::uint32_t(base) || value >= std::uint32_t(n+base))
            throw std::runtime_error("ID out of range for the provided base");
          const int id = int(value) - base;
          if (id == first + begin + i)
            throw std::runtime_error("self neighbor in the input");
          columns[size_t(j)*count + i] = id;
        }
      }
      check(cudaMemcpy2D(device + size_t(first)*k + begin, rows*sizeof(int),
        columns.data(), count*sizeof(int), count*sizeof(int), k,
        cudaMemcpyHostToDevice));
    }
  }
  if (file.peek() != EOF) throw std::runtime_error("overlong KNN input");
}

void upload_start(const char* path, size_t coords, Device<float>& y) {
  std::ifstream input(path, std::ios::binary);
  std::vector<float> values(coords);
  if (!input.read(reinterpret_cast<char*>(values.data()), coords*sizeof(float))
      || input.peek() != EOF)
    throw std::runtime_error("expected exactly two floats per row");
  for (float x : values) {
    if (!std::isfinite(x)) throw std::runtime_error("invalid start");
  }
  y.copy(values);
}

int main(int argc, char** argv) try {
  if (argc != 5) throw std::invalid_argument(
    "USAGE: tsne-register ids.u32 layout.f32 n_rows id_base");
  static_assert(sizeof(int) == 4 && sizeof(float) == 4);
  const unsigned int one = 1;
  if (*reinterpret_cast<const unsigned char*>(&one) != 1)
    throw std::runtime_error("a little-endian host is required");
  const int n = std::stoi(argv[3]), k = 30, shards = 4;
  if (n < 1000 || n > 50000000 || std::to_string(n) != argv[3])
    throw std::invalid_argument("invalid row count");
  const int base = std::string(argv[4]) == "1" ? 1 :
    std::string(argv[4]) == "0" ? 0 : -1;
  if (base < 0) throw std::invalid_argument("id_base must be 0 or 1");
  const auto edges = size_t(n) * k, coords = size_t(n) * 2;
  const float u = float(0.5 / (double(n) * k));
  mark("BEGIN tsne-register");
  Device<int> ids(edges);
  Device<float> y(coords), g(coords);
  upload_start(argv[2], coords, y);
  const int offset[] = {0, n / 4 - 1, n / 2, 3 * n / 4 + 1, n};
  upload_ids(argv[1], n, k, base, offset, shards, ids.p);
  std::cout << "ready n=" << n << " id_base=" << base
    << " device_array_bytes=" << edges*sizeof(int) + 2*coords*sizeof(float)
    << " host_force_bytes=" << 2*coords*sizeof(float) << std::endl;
  cudaEvent_t start, end;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&end));
  std::vector<float> samples[2];
  std::vector<float> forces[2] = {std::vector<float>(coords),
                                 std::vector<float>(coords)};
  mark("BEGIN attraction-pair");
  for (int trial = 0; trial < 12; trial++) {
    for (int pass = 0; pass < 2; pass++) {
      const int grouped = (trial + pass) % 2;
      check(cudaMemset(g.p, 0, coords * sizeof(float)));
      check(cudaEventRecord(start));
      for (int r = 0; r < shards; r++) {
        const int first = offset[r], rows = offset[r+1] - first;
        const int* block = ids.p + size_t(first) * k;
        if (grouped) {
          grouped_attraction<<<(rows-1)/256+1,256>>>(
            block, y.p, g.p, rows, k, first, 12.f, u);
        } else {
          opentsne_sparse_attractive_kernel<<<(size_t(rows)*k-1)/256+1,256>>>(
            block, nullptr, y.p, g.p, rows, k, 0, n, first, 12.f, u);
        }
        check(cudaGetLastError());
      }
      check(cudaEventRecord(end));
      check(cudaEventSynchronize(end));
      float elapsed = 0;
      check(cudaEventElapsedTime(&elapsed, start, end));
      if (trial > 1) samples[grouped].push_back(elapsed);
      if (trial == 11)
        check(cudaMemcpy(forces[grouped].data(), g.p, coords * sizeof(float),
                         cudaMemcpyDeviceToHost));
    }
  }
  mark("END attraction-pair");
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(end));
  double norm = 0, err = 0, peak = 0;
  for (size_t i = 0; i < coords; i++) {
    const double x = forces[0][i], dx = x - forces[1][i];
    norm += x*x;
    err += dx*dx;
    peak = std::max(peak, std::abs(dx));
  }
  const double relative = std::sqrt(err / norm);
  for (auto& v : samples) std::sort(v.begin(), v.end());
  auto median = [](const auto& v) { return 0.5 * (v[4]+v[5]); };
  std::cout << std::setprecision(9) << "n=" << n
    << " baseline_ms=" << median(samples[0])
    << " grouped_ms=" << median(samples[1])
    << " speedup=" << median(samples[0])/median(samples[1])
    << " relative_l2=" << relative << " max_abs=" << peak << '\n';
  for (int arm = 0; arm < 2; ++arm) {
    std::cout << (arm ? "grouped" : "baseline") << "_sorted_ms";
    for (const float time : samples[arm]) std::cout << " " << time;
    std::cout << "\n";
  }
  if (!(norm > 0 && std::isfinite(norm) && relative < 2e-5))
    throw std::runtime_error("force agreement failed");
  mark("END tsne-register");
  return 0;
} catch (const std::exception& err) {
  std::cerr << err.what() << '\n';
  return 1;
}
