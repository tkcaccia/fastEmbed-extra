// SPDX-License-Identifier: MIT
// Exact 2D neighbors from a saved float32 layout, independent of the fitter.
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>
#include <openssl/evp.h>

namespace {
namespace fs = std::filesystem;
using Id = std::int32_t;
using Count = std::uint64_t;
using Integer = boost::multiprecision::int1024_t;
constexpr int k = 30;
constexpr int depth = k + 1;  // Detect a tie at the cutoff.
constexpr int max_queries = 16384;
constexpr auto usage =
    "querygrid LAYOUT.f32 QUERIES.i32 OUTPUT.i32 [EXPECTED_ROWS]";

struct Point {
  float x, y;
};
static_assert(sizeof(Point) == 8 && sizeof(Id) == 4 &&
              std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class Digest {
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> state{
      EVP_MD_CTX_new(), EVP_MD_CTX_free};

 public:
  Digest() {
    require(state && EVP_DigestInit_ex(state.get(), EVP_sha256(), nullptr) == 1,
            "Cannot initialize SHA-256");
  }
  void add(const void* data, std::size_t size) {
    require(EVP_DigestUpdate(state.get(), data, size) == 1, "SHA-256 update");
  }
  std::string finish() {
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned size = 0;
    require(EVP_DigestFinal_ex(state.get(), bytes, &size) == 1 && size == 32,
            "Cannot finish SHA-256");
    std::string result;
    for (unsigned i = 0; i < size; ++i) {
      constexpr char hex[] = "0123456789abcdef";
      result += hex[bytes[i] >> 4];
      result += hex[bytes[i] & 15];
    }
    return result;
  }
};

class Input {
  const fs::path path;
  const fs::file_time_type modified;
  std::ifstream file;

 public:
  const Count bytes;
  explicit Input(const char* name)
      : path(name), modified(fs::last_write_time(path)),
        bytes(fs::file_size(path)) {
    require(fs::is_regular_file(path), "Expected a regular input file");
    file.open(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
  }
  void unchanged() const {
    require(fs::file_size(path) == bytes && fs::last_write_time(path) == modified,
            "Input changed during the audit");
  }
  void seek(Count offset) { file.seekg(static_cast<std::streamoff>(offset)); }
  void read(void* dest, std::size_t size) {
    file.read(static_cast<char*>(dest), static_cast<std::streamsize>(size));
  }
};

// Each binary32 component is an integer times 2^-149. Squared distances
// fit in 557 bits even when opposite finite extremes occur on both axes.
Integer units(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  const unsigned exponent = (bits >> 23) & 255;
  Integer mantissa = bits & 0x7fffffU;
  if (exponent) mantissa = (mantissa + 0x800000U) << (exponent - 1);
  return bits >> 31 ? -mantissa : mantissa;
}

Integer squared(Point p, Point q) {
  const Integer x = units(p.x) - units(q.x);
  const Integer y = units(p.y) - units(q.y);
  return x * x + y * y;
}

struct Candidate {
  double distance2;
  Point point;
  Id id;
};

struct Order {
  Point query;
  Count& exact_comparisons;

  int compare(const Candidate& a, const Candidate& b) const {
    if (a.point.x == b.point.x && a.point.y == b.point.y) return 0;
    // All nonzero binary32 differences and their squares are normal in
    // binary64. Subtract, square and sum introduce < 5 eps relative error
    // per distance. Use a wider margin, then resolve close calls exactly.
    const double margin = 32 * std::numeric_limits<double>::epsilon() *
                          std::max(a.distance2, b.distance2);
    if (std::abs(a.distance2 - b.distance2) > margin)
      return a.distance2 < b.distance2 ? -1 : 1;
    ++exact_comparisons;
    const auto x = squared(a.point, query);
    const auto y = squared(b.point, query);
    return (x > y) - (x < y);
  }
  bool operator()(const Candidate& a, const Candidate& b) const {
    const int order = compare(a, b);
    return order < 0 || (order == 0 && a.id < b.id);
  }
};

struct Query {
  Id id{};
  Point point{};
  int used = 0;
  Count exact = 0;
  std::array<Candidate, depth> heap{};

  void offer(Point p, Id index) {
    if (index == id) return;
    const double x = double(point.x) - p.x;
    const double y = double(point.y) - p.y;
    const Candidate candidate{x * x + y * y, p, index};
    Order less{point, exact};
    if (used == depth) {
      if (!less(candidate, heap.front())) return;
      std::pop_heap(heap.begin(), heap.end(), less);
      --used;
    }
    heap[used++] = candidate;
    std::push_heap(heap.begin(), heap.begin() + used, less);
  }

  bool certified(int exponent) const {
    if (used < depth) return false;
    // Outside the nine inspected cells, the minimum possible distance
    // is one cell width. Strict inequality also covers cutoff ties.
    const auto d = squared(heap.front().point, point);
    if (exponent < -149) return d == 0;
    return d < (Integer(1) << (2 * (exponent + 149)));
  }
};

// At most nine links per query. At the first pass all query coordinates
// lie in [-512, 512) in cell units. Two guard cells handle layout extremes.
class Grid {
  struct Link {
    int query, next;
  };
  static constexpr int side = 1028;
  std::vector<int> first;
  std::vector<Link> links;
  const double scale;

  int cell(float x) const {
    return int(std::floor(std::clamp(x * scale, -514., 513.))) + 514;
  }
  int key(Point p) const { return cell(p.x) * side + cell(p.y); }

 public:
  explicit Grid(int exponent)
      : first(side * side, -1), scale(std::ldexp(1., -exponent)) {}
  void add(Point query, int index) {
    const int center = key(query);
    for (int x = -1; x <= 1; ++x) {
      for (int y = -1; y <= 1; ++y) {
        const int i = center + x * side + y;
        links.push_back({index, first[i]});
        first[i] = int(links.size()) - 1;
      }
    }
  }
  void visit(Point p, Id id, std::vector<Query>& queries) const {
    for (int i = first[key(p)]; i >= 0; i = links[i].next)
      queries[links[i].query].offer(p, id);
  }
};

struct Audit {
  std::vector<Query> queries;
  std::vector<std::size_t> passes;
  std::string layout_hash, query_hash;
  int initial_exponent = 0;

  void load(Input& layout, Input& panel, Count n) {
    require(panel.bytes > 0 && panel.bytes % 4 == 0 &&
            panel.bytes / 4 <= max_queries, "Expected 1 to 16384 query IDs");
    std::vector<Id> ids(panel.bytes / 4);
    panel.read(ids.data(), panel.bytes);
    Digest digest;
    digest.add(ids.data(), panel.bytes);
    query_hash = digest.finish();
    std::set<Id> seen;
    double bound = 0;
    queries.resize(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
      auto& q = queries[i];
      q.id = ids[i];
      require(q.id >= 1 && Count(q.id) <= n && seen.insert(q.id).second,
              "Query IDs must be distinct and in range");
      layout.seek(8ULL * (q.id - 1));
      layout.read(&q.point, sizeof(Point));
      require(std::isfinite(q.point.x) && std::isfinite(q.point.y),
              "Nonfinite query coordinates");
      bound = std::max({bound, std::abs(double(q.point.x)),
                        std::abs(double(q.point.y))});
    }
    if (bound > 0) initial_exponent = std::ilogb(bound) - 8;
  }

  void search(Input& layout, Count n) {
    std::vector<int> active(queries.size());
    std::iota(active.begin(), active.end(), 0);
    std::vector<Point> block(262144);
    for (int pass = 0; pass < 3 && !active.empty(); ++pass) {
      passes.push_back(active.size());
      const int exponent = initial_exponent + 4 * pass;
      const bool exhaustive = pass == 2;
      Grid grid(exponent);
      for (int i : active) {
        queries[i].used = 0;
        if (!exhaustive) grid.add(queries[i].point, i);
      }
      layout.seek(0);
      Digest digest;
      for (Count offset = 0; offset < n; offset += block.size()) {
        const auto size = std::min<Count>(block.size(), n - offset);
        layout.read(block.data(), size * sizeof(Point));
        digest.add(block.data(), size * sizeof(Point));
        for (Count i = 0; i < size; ++i) {
          const Point p = block[i];
          require(std::isfinite(p.x) && std::isfinite(p.y),
                  "Nonfinite layout coordinates");
          const Id id = Id(offset + i + 1);
          if (exhaustive) {
            for (int j : active) queries[j].offer(p, id);
          } else {
            grid.visit(p, id, queries);
          }
        }
      }
      layout.unchanged();
      const auto hash = digest.finish();
      if (pass == 0) layout_hash = hash;
      require(layout_hash == hash, "Layout changed between passes");
      if (exhaustive) break;
      active.erase(std::remove_if(active.begin(), active.end(), [&](int i) {
        return queries[i].certified(exponent);
      }), active.end());
    }
  }

  void save(const char* path, Count n) {
    int ties = 0, aliases = 0;
    Count comparisons = 0;
    std::vector<Id> output;
    output.reserve(queries.size() * k);
    for (auto& q : queries) {
      require(q.used >= k, "Too few neighbors");
      Order less{q.point, q.exact};
      std::sort_heap(q.heap.begin(), q.heap.begin() + q.used, less);
      if (q.used > k) ties += less.compare(q.heap[k-1], q.heap[k]) == 0;
      aliases += q.heap.front().distance2 == 0;
      comparisons += q.exact;
      for (int rank = 0; rank < k; ++rank) output.push_back(q.heap[rank].id);
    }
    Digest digest;
    digest.add(output.data(), output.size() * sizeof(Id));
    const auto hash = digest.finish();
    auto* f = std::fopen(path, "wbx");
    require(f != nullptr, "Cannot create a new output file");
    const auto written = std::fwrite(output.data(), sizeof(Id), output.size(), f);
    const int closed = std::fclose(f);
    require(written == output.size() && closed == 0, "Output write failed");
    std::cout << "{\"rows\":" << n << ",\"queries\":" << queries.size()
              << ",\"k\":30,\"index_base\":1,\"queries_per_pass\":[";
    for (std::size_t j = 0; j < passes.size(); ++j)
      std::cout << (j ? "," : "") << passes[j];
    std::cout << "],\"cutoff_ties\":" << ties
              << ",\"queries_with_zero_distance\":" << aliases
              << ",\"exact_fallbacks\":" << comparisons
              << ",\"layout_sha256\":\"" << layout_hash
              << "\",\"queries_sha256\":\"" << query_hash
              << "\",\"neighbors_sha256\":\"" << hash << "\"}\n";
  }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      std::cout << usage << '\n';
      return 0;
    }
    require(argc == 4 || argc == 5, usage);
    const std::uint32_t one = 1;
    require(*reinterpret_cast<const unsigned char*>(&one) == 1 &&
            std::fegetround() == FE_TONEAREST,
            "Requires little-endian, round-to-nearest arithmetic");
    require(!fs::exists(argv[3]), "Output file already exists");
    Input layout(argv[1]), panel(argv[2]);
    const Count n = layout.bytes / sizeof(Point);
    require(layout.bytes % sizeof(Point) == 0 && n >= depth && n <= INT32_MAX,
            "Expected 31 to 2147483647 coordinate pairs");
    if (argc == 5) require(std::to_string(n) == argv[4], "Wrong row count");
    Audit audit;
    audit.load(layout, panel, n);
    audit.search(layout, n);
    panel.unchanged();
    audit.save(argv[3], n);
  } catch (const std::exception& e) {
    std::cerr << "querygrid: " << e.what() << '\n';
    return 1;
  }
}
