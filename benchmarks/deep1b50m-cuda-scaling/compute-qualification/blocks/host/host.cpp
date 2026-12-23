// SPDX-License-Identifier: MIT
// CPU diagnostic only. Reuse fixed-point CUDA arithmetic, not the CUDA runtime.
#include <algorithm>
#include <cassert>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <omp.h>

namespace fs = std::filesystem;
using std::isfinite;
using Bits = unsigned long long;

#define __device__
#define __global__
#define __forceinline__ inline
inline unsigned __float_as_uint(float x) {
  unsigned bits;
  std::memcpy(&bits, &x, sizeof(x));
  return bits;
}
inline float __uint_as_float(unsigned x) {
  float value;
  std::memcpy(&value, &x, sizeof(x));
  return value;
}
inline long long __double2ll_rn(double x) { return std::llrint(x); }
inline void atomicAdd(Bits* p, Bits v) {
  __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
#include "production.h"

template <typename T>
std::vector<T> read_exact(fs::path p, std::size_t n) {
  if (fs::file_size(p) != sizeof(T) * n) throw std::runtime_error("wrong length");
  std::vector<T> x(n);
  if (!std::ifstream(p, std::ios::binary).read(reinterpret_cast<char*>(x.data()),
      sizeof(T) * n)) throw std::runtime_error("short read");
  return x;
}

struct Fixture {
  int n;
  std::vector<unsigned> ptr;
  std::vector<int> ids;
  std::vector<float> w, init;
  explicit Fixture(int rows) : n(rows), ptr(1, 0) {
    for (int row = 0; row < n; ++row) {
      for (int j = 1; j <= 1 + row % 83; ++j) {
        ids.push_back((row + j * 17) % n);
        w.push_back(j == 1 ? 1.f : (row + j) % 11 == 0 ? 0.001f :
            1.f / (1 + (row + j) % 29));
      }
      ptr.push_back(ids.size());
      init.push_back(std::sin(row * 0.37f) * 9.f);
      init.push_back(std::cos(row * 3.12f) * 9.f);
    }
  }
  Fixture(fs::path p, fs::path start, int rows) : n(rows),
      ptr(read_exact<unsigned>(p / "ptr", n + 1)),
      ids(read_exact<int>(p / "ids", ptr.back())),
      w(read_exact<float>(p / "weights", ptr.back())),
      init(read_exact<float>(start, n * 2)) {
    assert(ptr.front() == 0 && ptr.back() && std::is_sorted(ptr.begin(), ptr.end()));
    for (std::size_t i = 0; i < ids.size(); ++i)
      assert(ids[i] >= 0 && ids[i] < n && w[i] > 0 && w[i] <= 1);
    assert(*std::max_element(w.begin(), w.end()) == 1);
    for (auto v : init) assert(std::isfinite(v));
  }
};

std::vector<float> run(const Fixture& graph, int groups, int workers,
                       int steps, int epochs = 200) {
  const auto ab = find_ab_params(1, .1);
  const int n = graph.n;
  const EmbedParams p{n, 0, epochs, 5, 0, 42u, 1, float(ab.first),
      float(ab.second), 1, 1};
  const double scale = scale_for(graph.ids.size(), epochs, 5, 1);
  auto y = graph.init;
  std::vector<Bits> delta(2 * n);
  const bool by_edge = groups < 0;
  const int parts = std::abs(groups);
  const int stride = by_edge ? 1 : parts;
  const auto start = std::chrono::steady_clock::now();
  unsigned long long visited = 0, clipped = 0;
  #pragma omp parallel num_threads(workers) reduction(+:visited,clipped)
  {
    assert(omp_get_num_threads() == workers);
    for (int epoch = 0; epoch < steps; ++epoch) {
      for (int part = 0; part < parts; ++part) {
        #pragma omp for schedule(static)
        for (int i = 0; i < 2 * n; ++i) delta[i] = 0;
        #pragma omp for schedule(static)
        for (int tile = by_edge ? 0 : part; tile < (n + 7) / 8; tile += stride) {
          for (int row = tile * 8; row < std::min(tile * 8 + 8, n); ++row) {
            const std::size_t lo = graph.ptr[row], hi = graph.ptr[row + 1];
            const auto a = by_edge ? lo + (hi - lo) * part / parts : lo;
            const auto b = by_edge ? lo + (hi - lo) * (part + 1) / parts : hi;
            visited += b - a;
            for (auto j = a; j < b; ++j) {
              float w = graph.w[j];
              if (w < p.max_weight / p.n_epochs) continue;
              embed_epoch_delta_edge<2>(y.data(), delta.data(), row,
                  graph.ids[j], w, p.max_weight / fmaxf(w, 1e-6f),
                  p, epoch, scale);
            }
          }
        }
        #pragma omp for schedule(static)
        for (int row = 0; row < n; ++row) {
          apply_fixed_delta_layout_kernel<2>(y.data(), delta.data(), n, 16.f,
              scale, row);
          for (int j = 0; j < 2; ++j)
            clipped += std::abs(y[row * 2 + j]) == 16.f;
        }
      }
      if (steps == epochs && (epoch + 1) % 25 == 0) {
        #pragma omp master
        std::cout << "parts=" << groups << " epoch=" << epoch + 1
            << " wall=" << std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count() << std::endl;
      }
    }
  }
  auto elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
  assert(visited == graph.ids.size() * steps);
  for (auto value : y) assert(std::isfinite(value) && std::abs(value) <= 16.f);
  std::cout << "rows=" << n << " parts=" << groups << " workers=" << workers
      << " steps=" << steps << "/" << epochs << " visits=" << visited
      << " scale=" << Bits(scale) << " seconds=" << elapsed
      << " boundary_counts=" << clipped << std::endl;
  return y;
}

int main(int argc, char** argv) try {
  static_assert(sizeof(unsigned) == sizeof(float) && sizeof(float) == 4);
  assert(std::fegetround() == FE_TONEAREST);
  omp_set_dynamic(0);
  assert(scale_for(50299866, 200, 5, 1) == (1u << 24));
  assert(scale_for(515085622, 200, 5, 1) == (1u << 21));
  assert(scale_for(2600000000ull, 200, 5, 1) == (1u << 18));
  if (argc == 1) {
    Fixture small(2053);
    for (int parts : {1, 2, 4, 8, -1, -2, -4, -8}) {
      auto a = run(small, parts, 1, 24);
      auto b = run(small, parts, 4, 24);
      assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
      if (parts == 1) assert(a == run(small, -1, 4, 24));
    }
    std::cout << "PASS exact worker agreement and edge counts\n";
  } else {
    if (argc < 7) throw std::runtime_error("graph init out rows steps groups...");
    const fs::path out = argv[3];
    int n = std::stoi(argv[4]), steps = std::stoi(argv[5]);
    if (n < 2 || n > 50000000 || steps < 2 || steps > 200)
      throw std::runtime_error("invalid rows or steps");
    Fixture data(argv[1], argv[2], n);
    for (int i = 6; i < argc; ++i) {
      int parts = std::stoi(argv[i]);
      if (!parts || parts < -8 || parts > 8) throw std::runtime_error("parts");
      auto file = out / (std::string(parts < 0 ? "edge" : "row") +
          std::to_string(std::abs(parts)) + "-42.f32");
      auto tmp = file.string() + ".partial";
      if (fs::exists(file) || fs::exists(tmp))
        throw std::runtime_error("refusing overwrite");
      const auto y = run(data, parts, 4, steps);
      std::ofstream f(tmp, std::ios::binary);
      f.write(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(float));
      f.close();
      if (!f || fs::file_size(tmp) != y.size() * sizeof(float))
        throw std::runtime_error("output size");
      fs::rename(tmp, file);
    }
  }
} catch(const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
