// CPU-only emulation of the production edge arithmetic and owner update order.
#include "local-plan.hpp"
#include <cassert>
#include <cfenv>
using std::isfinite;
using Bits = unsigned long long;
#define __device__
#define __global__
#define __forceinline__ inline
inline unsigned __float_as_uint(float x) {
  unsigned u;
  std::memcpy(&u, &x, 4);
  return u;
}
inline float __uint_as_float(unsigned u) {
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}
inline long long __double2ll_rn(double x) { return std::llrint(x); }
inline void atomicAdd(Bits* p, Bits v) { *p += v; }
#include "production.h"

// One serial caller per block exercises the same paired-edge and pruning code.
struct uint2 { unsigned x, y; };
struct Index {unsigned x;};
Index blockIdx{0}, blockDim{1}, threadIdx{0};
#include "../../compute-qualification/blocks/pair-kernel.cuh"

using Layout = std::vector<float>;
using Delta = std::vector<Bits>;
constexpr int n = 4093;
constexpr int steps = 17;
struct Fixture {
  std::vector<uint2> pairs;
  std::vector<diag::Block> blocks;
  Layout initial;
  Fixture() {
    for (int i = 0; i < n; ++i) {
      initial.push_back(std::sin(i * 2.72f) * 9.f);
      initial.push_back(std::cos(i * .19f) * 9.f);
      for (int j = 1; j <= 23 && i+j < n; ++j) {
        const float w = j == 1 ? 1.f : (i + j) % 29 == 0 ? .001f : 1.f / j;
        pairs.push_back({unsigned(i + ((i+j) << 16)), __float_as_uint(w)});
      }
    }
    for (unsigned i = 0; i < pairs.size(); i += 4096) {
      blocks.push_back({i, std::min(4096u, unsigned(pairs.size()) - i), 0, 0});
    }
  }
};

Layout run(const Fixture& f, int ranks, bool owner, const local::Case& c) {
  const auto ab = find_ab_params(1, .1);
  const EmbedParams p{n, 0, 200, 5, 0, 42u, 1, float(ab.first), float(ab.second), 1, 1};
  const auto scale = scale_for(2 * f.pairs.size(), 200, 5, 1);
  const auto padded = local::padded(n, ranks);
  const int width = padded / ranks;
  const local::Plan placement(n, ranks, f.blocks, f.pairs.size(), owner);
  std::vector<Layout> y(ranks, f.initial);
  for (auto& v : y) v.resize(2 * padded);
  std::vector<Delta> accum(ranks, Delta(2 * padded));
  for (int epoch = 0; epoch < steps; ++epoch) {
    for (int part = 0; part < c.parts; ++part) {
      for (unsigned j = 0; j < f.blocks.size(); ++j) {
        blockIdx.x = j;
        const auto r = placement.owner[j];
        pairs_step(y[r].data(), accum[r].data(), f.blocks.data(), f.pairs.data(),
                   p, epoch, scale, c.parts, part);
      }
      for (int i = 0; i < int(padded); ++i) {
        const int r = i / width;
        if (c.exchange(part)) {
          for (int d = 0; d < ranks; ++d) if (r != d) {
            for (int u : {2*i, 2*i+1}) {
              accum[r][u] += accum[d][u];
              accum[d][u] = 0;
            }
          }
        }
        apply_fixed_delta_layout_kernel<2>(y[r].data(), accum[r].data(),
                                           padded, 16.f, scale, i);
        accum[r][2*i] = 0;
        accum[r][2*i+1] = 0;
        if (c.exchange(part)) for (auto& v : y) {
          v[2*i] = y[r][2*i];
          v[2*i+1] = y[r][2*i+1];
        }
      }
    }
    for (int r = 0; r < ranks; ++r) {
      assert(y[r] == y[0]);
      for (Bits x : accum[r]) assert(x == 0);
    }
  }
  y[0].resize(2*n);
  for (auto x : y[0]) assert(std::isfinite(x) && std::abs(x) <= 16.f);
  return y[0];
}

int main() {
  assert(std::fegetround() == FE_TONEAREST);
  Fixture f;
  const auto one = run(f, 1, false, local::Case("42:1"));
  const auto four = run(f, 1, false, local::Case("42:4"));
  assert(one != four);
  for (int r : {1, 2, 4, 8}) for (bool owner : {false, true}) {
    assert(run(f, r, owner, local::Case("42:1")) == one);
    assert(run(f, r, owner, local::Case("42:4")) == four);
    for (auto text : {"42:4:1", "42:4:2"}) {
      const auto actual = run(f, r, owner, local::Case(text));
      assert((actual == four) == (r == 1));
      assert(actual == run(f, r, owner, local::Case(text)));
    }
  }
  std::cout << "PASS production arithmetic, 32 controls and local schedules, "
            << "one-card parity, 17 epochs and unaligned row ranges\n";
}
