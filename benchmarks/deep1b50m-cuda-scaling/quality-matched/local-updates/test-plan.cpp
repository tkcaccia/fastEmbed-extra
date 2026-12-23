// CPU-only checks of ownership, exchange boundaries and deferred contributions.
#include "local-plan.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <numeric>

using local::Case;
using local::Plan;
using diag::U64;

template<class F> void rejects(F f) {
  try { f(); } catch (const std::runtime_error&) { return; }
  throw std::runtime_error("bad input accepted");
}

// Use signed updates whose sum is independent of the layout. Every rank must
// count every directed contribution exactly once, even for unaligned ranges.
void ledger(int ranks, const Case& c) {
  constexpr int n = 1031;
  const int width = local::padded(n, ranks) / ranks;
  const int size = ranks * width;
  using Vec = std::vector<long long>;
  std::vector<Vec> pending(ranks, Vec(size)), y(ranks, Vec(size));
  Vec expected(size);
  int exchanges = 0;
  for (int part = 0; part < c.parts; ++part) {
    for (int r = 0; r < ranks; ++r) {
      for (int i = 0; i < n; ++i) {
        long long value = (r + 3) * (part + 2) - i % 59;
        pending[r][i] += value;
        expected[i] += value;
      }
    }
    if (!c.exchange(part)) {
      for (int r = 0; r < ranks; ++r) {
        for (int i = r * width; i < (r + 1) * width; ++i) {
          y[r][i] += pending[r][i];
          pending[r][i] = 0;
        }
      }
    } else {
      ++exchanges;
      for (int i = 0; i < size; ++i) {
        const int owner = i / width;
        for (int r = 0; r < ranks; ++r) {
          y[owner][i] += pending[r][i];
          pending[r][i] = 0;
        }
        assert(y[owner][i] == expected[i]);
        for (int r = 0; r < ranks; ++r) y[r][i] = y[owner][i];
      }
    }
  }
  assert(exchanges == c.barriers);
  for (const auto& v : y) assert(v == expected);
}

void audit(const diag::Graph& g, int ranks, bool placement) {
  Plan p(g.n, ranks, g.blocks, g.pairs, placement);
  const auto width = local::padded(g.n, ranks) / ranks;
  std::size_t j = 0;
  U64 targets = 0, local_pairs = 0;
  std::vector<U64> used(ranks);
  g.chunks([&](U64 start, const U64* x, U64 count) {
    for (U64 i = 0; i < count; ++i) {
      if (start + i >= U64(g.blocks.at(j).first) + g.blocks[j].count) ++j;
      auto b = g.blocks.at(j);
      auto r = p.owner.at(j);
      const bool a = (b.a + (x[i] & 65535)) / width == r;
      const bool d = (b.b + ((x[i] >> 16) & 65535)) / width == r;
      targets += a + d;
      local_pairs += a || d;
      ++used.at(r);
    }
  });
  assert(j + 1 == g.blocks.size());
  for (int r = 0; r < ranks; ++r) assert(used[r] == p.count[r]);
  auto max = *std::max_element(used.begin(), used.end());
  std::cout << std::setprecision(8) << ranks << " "
            << (placement ? "owner" : "ordinal") << " "
            << double(targets) / (2 * g.pairs) << " "
            << double(local_pairs) / g.pairs << " "
            << double(max) * ranks / g.pairs << "\n";
}

int main(int argc, char** argv) {
  for (auto s : {"", "42", "42:0", "42:4:3", "42:4:8", "0:1:",
                 "-1:2", "42:1x", "42:4:1z", "2147483648:1"})
    rejects([&]{ Case c(s); });
  assert(Case("42:4:1").name() == "local4b1-42");
  assert(Case("42:4:4").name() == "tile4-42");
  for (int r : {1, 2, 4, 8}) {
    for (int p : {1, 2, 4, 8}) for (int b : {1, 2, 4, 8}) {
      if (b > p) continue;
      Case c("42:" + std::to_string(p) + ":" + std::to_string(b));
      ledger(r, c);
    }
  }
  assert(local::logical_exchange(1000000000, 8, 200, 4) ==
         134400000000000ull);
  assert(local::logical_exchange(1000000, 4, 200, 1) == 14400000000ull);
  assert(local::logical_exchange(1000000, 1, 200, 4) == 0);
  assert(local::reserved(1000000000, 8, 3250000000, 1000000) > 50000000000ull);
  rejects([]{ local::reserved(1000000000, 2, 13000000000ull, 100); });
  rejects([]{ local::padded(INT_MAX, 4); });
  rejects([]{ local::padded(3, 8); });
  rejects([]{ Plan p(1000, 2, {{0,400,0,0}}, 400, true); });
  std::vector<diag::Block> dir;
  unsigned count = 0;
  for (unsigned a = 0; a < 1048576; a += 65536)
    for (unsigned b = a; b < 1048576; b += 65536)
      for (unsigned size : {4096, 11, 129}) {
        dir.push_back({count, size, a, b});
        count += size;
      }
  for (bool placement : {false, true}) for (int ranks : {1, 2, 4, 8}) {
    Plan p(1048576, ranks, dir, count, placement);
    assert(p.owner == Plan(1048576, ranks, dir, count, placement).owner);
    std::array<U64, 8> sizes{};
    for (std::size_t i = 0; i < dir.size(); ++i)
      sizes.at(p.owner.at(i)) += dir[i].count;
    assert(sizes == p.count);
  }
  std::cout << "PASS 40 exchange schedules, 8 placements and wide counters\n";
  if (argc == 3) {
    diag::Graph g(argv[1], local::number(argv[2]));
    g.audit();
    std::cout << "cards placement local_endpoint_fraction "
                 "pairs_touching_owner_fraction max_load_over_mean\n";
    for (int r : {1, 2, 4, 8}) for (bool by : {false, true}) audit(g, r, by);
  }
  return 0;
}
