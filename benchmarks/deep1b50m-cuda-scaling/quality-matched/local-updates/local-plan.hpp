#pragma once

#if __has_include("pair-directory.hpp")
#include "pair-directory.hpp"
#else
#include "../../compute-qualification/blocks/pair-directory.hpp"
#endif
#include <array>
#include <charconv>
#include <climits>
#include <numeric>
#include <string_view>

// A group partitions every block by the same global offsets as the reference.
// A barrier combines the accumulated remote contributions across ranks.
namespace local {
using diag::Block;
using diag::U64;
using diag::ensure;
inline int number(std::string_view s) {
  int v = -1;
  auto e = s.data() + s.size();
  auto u = std::from_chars(s.data(), e, v);
  ensure(u.ec == std::errc() && u.ptr == e && v >= 0, "invalid integer");
  return v;
}
inline bool supported(int x) {
  return x == 1 || x == 2 || x == 4 || x == 8;
}
struct Case {
  int seed, parts, barriers;
  explicit Case(std::string_view spec) {
    const auto pos = spec.find(':');
    ensure(pos != spec.npos, "expected seed:parts[:barriers]");
    seed = number(spec.substr(0, pos));
    spec.remove_prefix(pos + 1);
    const auto end = spec.find(':');
    parts = number(spec.substr(0, end));
    barriers = end == spec.npos ? parts : number(spec.substr(end + 1));
    ensure(supported(parts) && supported(barriers) && barriers <= parts,
           "barriers must divide parts and each must be 1, 2, 4 or 8");
  }
  bool exchange(int part) const { return (part + 1) % (parts / barriers) == 0; }
  std::string name() const {
    auto id = (parts == barriers ? "tile" : "local") + std::to_string(parts);
    if (barriers != parts) id += "b" + std::to_string(barriers);
    return id + "-" + std::to_string(seed);
  }
};
inline U64 padded(unsigned n, int ranks) {
  ensure(n > 1 && supported(ranks), "dimensions");
  const U64 rows = (U64(n) + ranks - 1) / ranks;
  ensure(rows * ranks <= INT_MAX && rows * (ranks - 1) < n, "row range");
  return rows * ranks;
}
inline U64 reserved(unsigned n, int ranks, U64 count, U64 blocks) {
  // The original CUDA pair kernel has unsigned, block-relative offsets.
  // Leave space for the thread-index overshoot of its last iteration.
  ensure(count && count <= UINT_MAX - 256u && blocks && blocks <= INT_MAX,
         "split this rank into smaller graph windows");
  return 8 * count + sizeof(Block) * blocks + 24 * padded(n, ranks)
         + (512ull << 20);
}
inline U64 logical_exchange(unsigned n, int ranks, int epochs, int barriers) {
  // Sum of logical send bytes per synchronized reduction + all-gather.
  // Not measured wire traffic. No communication on a single GPU.
  ensure(epochs > 0 && epochs <= 200 && supported(barriers), "schedule");
  return 24 * padded(n, ranks) * (ranks - 1) * epochs * barriers;
}

struct Plan {
  std::vector<unsigned char> owner;
  std::array<U64, 8> count{}, blocks{};
  Plan(unsigned n, int ranks, const std::vector<Block>& dir, U64 total,
       bool by_owner) : owner(dir.size()) {
    const auto width = padded(n, ranks) / ranks;
    ensure(!dir.empty() && total <= 30ull * n, "invalid graph");
    const auto cap = (total + ranks - 1) / ranks + 4095;
    // Spread densely populated tiles throughout the allocation order.
    // This changes placement only. Evaluation order within blocks is fixed.
    std::size_t stride = by_owner ? dir.size() * 61803 / 100000 + 1 : 1;
    while (std::gcd(stride, dir.size()) != 1) ++stride;
    std::size_t j = 0;
    int contiguous = 0;
    for (std::size_t b = 0; b < dir.size(); ++b, j = (j + stride) % dir.size()) {
      const auto& x = dir[j];
      ensure(x.a < n && x.b < n && x.count && x.count <= 4096, "block size");
      int pick = -1;
      if (by_owner) {
        // Estimate endpoint locality even for tiles split between owners.
        // Weight by the fraction of each endpoint tile owned by a rank.
        double best = -1;
        for (int r = 0; r < ranks; ++r) {
          if (count[r] + x.count > cap) continue;
          const auto overlap = [&](U64 begin) {
            const U64 end = std::min<U64>(n, begin + 65536);
            const U64 lo = std::max(begin, width * r);
            const U64 hi = std::min(end, width * (r + 1));
            return hi > lo ? double(hi - lo) / (end - begin) : 0.;
          };
          const auto score = overlap(x.a) + overlap(x.b);
          if (pick < 0 || score > best ||
              (score == best && count[r] < count[pick])) {
            pick = r;
            best = score;
          }
        }
      } else {
        while (contiguous + 1 < ranks &&
               x.first >= total * (contiguous + 1) / ranks) ++contiguous;
        pick = contiguous;
      }
      ensure(pick >= 0 && pick < ranks, "no owner");
      owner[j] = static_cast<unsigned char>(pick);
      count[pick] += x.count;
      ++blocks[pick];
    }
    ensure(std::accumulate(count.begin(), count.end(), U64(0)) == total,
           "incomplete graph plan");
    for (int r = 0; r < ranks; ++r) {
      ensure(count[r] && count[r] <= cap, "empty or imbalanced shard");
    }
  }
};
} // namespace local
