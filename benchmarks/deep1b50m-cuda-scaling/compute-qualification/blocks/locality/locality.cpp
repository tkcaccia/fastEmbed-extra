// Single-worker UMAP partition study. The input CSR and optimizer IDs stay intact.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using std::isfinite;
struct EmbedParams {int negative_sample_rate;};
#include "rules.h"

namespace fs = std::filesystem;
using Tick = std::chrono::steady_clock;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Owner = std::uint8_t;
using Point = std::array<float, 3>;

double elapsed(Tick::time_point start) {
  return std::chrono::duration<double>(Tick::now() - start).count();
}

template<class T> std::vector<T> read(const fs::path& f, u64 size) {
  if (fs::file_size(f) != size * sizeof(T))
    throw std::runtime_error("unexpected size of " + f.string());
  std::vector<T> v(size);
  if (!std::ifstream(f, std::ios::binary).read(
      reinterpret_cast<char*>(v.data()), size * sizeof(T)))
    throw std::runtime_error("short read of " + f.string());
  return v;
}

struct Graph {
  std::vector<u32> ptr, ids;
  std::vector<float> w;
  u32 n;
  Graph(const fs::path& dir, u32 rows)
      : ptr(read<u32>(dir/"ptr", u64(rows)+1)), ids(read<u32>(dir/"ids", ptr.back())),
        w(read<float>(dir/"weights", ptr.back())), n(rows) {
    if (ptr[0] || !std::is_sorted(ptr.begin(), ptr.end()) || w.empty() ||
        *std::max_element(w.begin(), w.end()) != 1)
      throw std::runtime_error("invalid CSR offsets or maximum weight");
    for (u32 i = 0; i < n; ++i) {
      if (ptr[i] == ptr[i+1]) throw std::runtime_error("empty row");
      for (u32 e = ptr[i]; e < ptr[i+1]; ++e) {
        if (ids[e] == i || ids[e] >= n || !(w[e] > 0 && w[e] <= 1))
          throw std::runtime_error("invalid neighbor or weight");
      }
    }
  }
};

// Fixed mixing of the original vertex ID creates three independent directions.
float seed(u32 i, u32 axis) {
  u32 x = i + (1+axis)*0x9e3779b9u;
  x = (x ^ (x >> 16)) * 0x7feb352du;
  x = (x ^ (x >> 15)) * 0x846ca68bu;
  return float((x ^ (x >> 16)) >> 8) / 8388608.0f - 1.0f;
}

void diffuse(const Graph& g, const std::vector<Point>& a, std::vector<Point>& b) {
  for (u32 i = 0; i < g.n; ++i) {
    float sum = 0;
    Point p{};
    for (u32 e = g.ptr[i]; e < g.ptr[i+1]; ++e) {
      const auto& q = a[g.ids[e]];
      sum += g.w[e];
      for (int j = 0; j < 3; ++j) p[j] += g.w[e] * q[j];
    }
    for (int j = 0; j < 3; ++j) b[i][j] = p[j] / sum;
  }
}

// Bisect each previous group at the median of its next diffusion coordinate.
// Projection ties always go to the lower original row ID first.
std::vector<Owner> owners(const std::vector<Point>& x) {
  const auto n = x.size();
  std::vector<u32> order(n);
  std::iota(order.begin(), order.end(), 0);
  for (int axis = 0; axis < 3; ++axis) {
    const int groups = 1 << axis;
    for (int j = 0; j < groups; ++j)
      std::nth_element(order.begin() + n*j/groups,
          order.begin() + n*(2*j+1)/(2*groups), order.begin() + n*(j+1)/groups,
          [&](u32 a, u32 b) {
            if (x[a][axis] == x[b][axis]) return a < b;
            return x[a][axis] < x[b][axis];
          });
  }
  std::vector<Owner> out(n);
  for (int j = 0; j < 8; ++j)
    for (auto i = n*j/8; i < n*(j+1)/8; ++i) out[order[i]] = j;
  return out;
}

void audit(const Graph& g, const std::vector<Owner>& owner, int steps, double seconds) {
  // The optimizer schedules epoch e by subtracting successive floors.
  // The 200-epoch count therefore telescopes to floor(199 / period).
  for (int cards : {2,4,8}) {
    u64 cuts = 0, cut_updates = 0, halo = 0;
    std::vector<u64> edges(cards), updates(cards), rows(cards);
    std::vector<Owner> consumers(g.n);
    const int stride = 8 / cards;
    for (u32 i = 0; i < g.n; ++i) {
      const int rank = owner[i] / stride;
      rows[rank]++;
      edges[rank] += g.ptr[i+1] - g.ptr[i];
      for (u32 e = g.ptr[i]; e < g.ptr[i+1]; ++e) {
        const int scheduled = g.w[e] < 1.f/200.f ? 0 :
          static_cast<int>(199.f / (1.f / g.w[e]));
        updates[rank] += scheduled;
        const auto j = g.ids[e];
        if (owner[j] / stride == rank) continue;
        ++cuts;
        cut_updates += scheduled;
        consumers[j] |= static_cast<Owner>(1u << rank);
      }
    }
    for (const auto mask : consumers) halo += __builtin_popcount(mask);
    const auto sum = [](const auto& v) {return std::accumulate(v.begin(), v.end(), u64(0));};
    const auto load = [&](const auto& v) {
      return double(*std::max_element(v.begin(), v.end())) * cards / sum(v);
    };
    if (sum(rows) != g.n || sum(edges) != g.ids.size() || !sum(updates))
      throw std::runtime_error("lost row, edge or empty schedule");
    std::cout << (steps ? "balanced" : "contiguous") << ',' << steps << ','
      << cards << ',' << seconds << ',' << g.n << ',' << sum(edges) << ','
      << cuts << ',' << double(cuts)/sum(edges) << ',' << sum(updates) << ','
      << cut_updates << ',' << double(cut_updates)/sum(updates) << ','
      << load(rows) << ',' << load(edges) << ',' << load(updates) << ','
      << halo << ',' << double(halo)/(u64(g.n)*(cards-1)) << std::endl;
  }
}

// Each bit records one eight-way owner requesting a particular original ID.
// Coarsen owner masks afterwards to replay the same requests at 2 or 4 ranks.
u32 coarsen(Owner mask, int stride) {
  u32 out = 0;
  for (int rank = 0; rank < 8; ++rank)
    if (mask & (1u << rank)) out |= 1u << (rank/stride);
  return out;
}

void sample(const Graph& g, const std::vector<Owner>& owner, int steps,
            unsigned epoch, std::ostream& file) {
  constexpr unsigned seed = 42u;
  const EmbedParams params{5};
  std::vector<Owner> pos(g.n), neg(g.n);
  std::array<u64,8> draws{};
  u64 positive = 0, valid = 0;
  for (u32 i = 0; i < g.n; ++i) {
    const auto rank = owner[i];
    const auto bit = static_cast<Owner>(1u << rank);
    for (u32 e = g.ptr[i]; e < g.ptr[i+1]; ++e) {
      if (g.w[e] < 1.f/200.f) continue;
      const float period = 1.f / std::fmax(g.w[e], 1.e-6f);
      const int take = positive_samples_this_epoch_umap_schedule(period,epoch);
      if (take <= 0) continue;
      positive += take;
      const auto j = g.ids[e];
      pos[j] |= bit;
      const int count = negative_samples_this_epoch_umap_schedule(period,params,epoch);
      draws[rank] += count;
      for (int s = 0; s < count; ++s) {
        const u32 v = deterministic_vertex(g.n,seed,epoch,i,j,static_cast<unsigned>(s));
        if (v == i || v == j) continue;
        neg[v] |= bit;
        ++valid;
      }
    }
  }
  for (int cards : {2,4,8}) {
    const int stride = 8/cards;
    const u64 capacity = u64(g.n)*(cards-1);
    std::array<u64,8> p_count{}, requested{};
    u64 positive_rows = 0, negative_rows = 0, total_rows = 0;
    for (u32 v = 0; v < g.n; ++v) {
      const auto remote = ~(1u << (owner[v]/stride));
      const auto p = coarsen(pos[v],stride) & remote;
      const auto q = coarsen(neg[v],stride) & remote;
      positive_rows += __builtin_popcount(p);
      negative_rows += __builtin_popcount(q);
      total_rows += __builtin_popcount(p | q);
      for (int rank = 0; rank < cards; ++rank) {
        p_count[rank] += (p >> rank) & 1;
        requested[rank] += ((p | q) >> rank) & 1;
      }
    }
    // Independent uniform draws. A missing remote row can be neither the
    // current head nor a positive tail, so neither rejection changes this.
    double misses = 0;
    for (int rank = 0; rank < cards; ++rank) {
      auto begin = draws.begin()+rank*stride;
      const auto draws_here = std::accumulate(begin, begin+stride, u64(0));
      misses += (g.n - g.n/cards - p_count[rank]) *
        std::exp(draws_here * std::log1p(-1.0 / g.n));
    }
    const auto total_draws = std::accumulate(draws.begin(),draws.end(),u64(0));
    if (total_rows < std::max(positive_rows,negative_rows) || total_rows > capacity ||
        total_rows != std::accumulate(requested.begin(), requested.end(), u64(0)))
      throw std::runtime_error("inconsistent distinct-row counts");
    file << (steps ? "balanced" : "contiguous") << ',' << steps << ',' << cards
      << ',' << epoch << ',' << positive << ',' << total_draws << ',' << valid
      << ',' << capacity << ',' << positive_rows << ',' << negative_rows
      << ',' << total_rows << ',' << double(positive_rows)/capacity << ','
      << double(negative_rows)/capacity << ',' << double(total_rows)/capacity
      << ',' << 1.0 - misses/capacity << std::endl;
  }
}

int main(int argc, char** argv) try {
  if (argc != 4) throw std::runtime_error("usage: locality CSR_DIR ROWS REQUESTS_CSV");
  if (fs::exists(argv[3])) throw std::runtime_error("won't replace a request table");
  std::ofstream file(argv[3]);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file << std::fixed << std::setprecision(9)
    << "scheme,passes,ranks,epoch,positives,draws,valid_negatives,capacity,"
       "positive_rows,negative_rows,both_rows,positive_fraction,negative_fraction,"
       "union_fraction,iid_expected_union_fraction" << std::endl;
  const auto rows = std::stoull(argv[2]);
  if (rows < 8 || rows > 10000000 || rows % 8)
    throw std::runtime_error("fixture requires 8 to 10M rows divisible by eight");
  const auto start = Tick::now();
  const Graph g(argv[1], rows);
  std::cerr << "load_and_check_seconds=" << elapsed(start) << '\n';
  std::cout << std::fixed << std::setprecision(9)
    << "scheme,passes,ranks,plan_s,rows,edges,cross_edges,cross_fraction,"
       "positives,cross_positives,cross_positive_fraction,row_max_mean,"
       "edge_max_mean,positive_max_mean,ghost_rows,ghost_fraction" << std::endl;
  const auto base = Tick::now();
  std::vector<Owner> range(rows);
  for (u32 i = 0; i < rows; ++i) range[i] = i / (rows/8);
  audit(g, range, 0, elapsed(base));
  for (auto epoch : {1u,100u,199u}) sample(g,range,0,epoch,file);
  const auto init = Tick::now();
  std::vector<Point> a(rows), b(rows);
  for (u32 i = 0; i < rows; ++i)
    for (int j = 0; j < 3; ++j) a[i][j] = seed(i,j);
  double prep = elapsed(init);
  for (int pass = 1; pass <= 12; ++pass) {
    const auto scan = Tick::now();
    diffuse(g,a,b);
    a.swap(b);
    prep += elapsed(scan);
    if (pass == 4 || pass == 8 || pass == 12) {
      const auto split = Tick::now();
      const auto ranks = owners(a);
      audit(g,ranks,pass,prep + elapsed(split));
      if (pass == 12)
        for (auto epoch : {1u,100u,199u}) sample(g,ranks,pass,epoch,file);
    }
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
