// SPDX-License-Identifier: MIT
// Score each directed input link against every point in the saved 2D layout.
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>
#include <openssl/evp.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "retain requires strict floating-point arithmetic"
#endif

namespace {
namespace fs = std::filesystem;
using Id = std::int32_t;
using Mask = std::uint32_t;
using Count = std::uint64_t;
using Integer = boost::multiprecision::int1024_t;
constexpr int k = 30;
constexpr auto usage = "retain LAYOUT.f32 GRAPH.u32 THREADS";
constexpr double pad = 64 * std::numeric_limits<double>::epsilon();

struct XY { float x, y; };
struct Point { XY pos; Id id; };
struct Box { XY lo, hi; Id begin, end; };
struct Link { double d; Id id; int slot; };
static_assert(sizeof(XY) == 8 && sizeof(Id) == 4 && sizeof(double) == 8 &&
              std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<double>::is_iec559);

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::string digest(const void* buffer, std::size_t bytes) {
  unsigned char hash[EVP_MAX_MD_SIZE];
  unsigned int length = 0;
  require(EVP_Digest(buffer, bytes, hash, &length, EVP_sha256(), nullptr) == 1
              && length == 32, "Failed to calculate SHA-256");
  std::string result;
  for (unsigned i = 0; i < length; ++i) {
    constexpr char hex[] = "0123456789abcdef";
    result += hex[hash[i] >> 4];
    result += hex[hash[i] & 15];
  }
  return result;
}

struct Input {
  const fs::path path;
  const fs::file_time_type modified;
  const Count bytes;

  explicit Input(const char* name)
      : path(name), modified(fs::last_write_time(path)), bytes(fs::file_size(path)) {
    require(fs::is_regular_file(path), "Expected a regular input file");
  }

  void unchanged() const {
    require(fs::file_size(path) == bytes && fs::last_write_time(path) == modified,
            "Input changed during the audit");
  }

  template <class T>
  std::string read(T* data, std::size_t count) const {
    require(count <= std::numeric_limits<std::size_t>::max() / sizeof(T)
                && bytes == count * sizeof(T), "Unexpected input size");
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    // Keep individual reads small even on platforms with 32-bit streamsize.
    for (std::size_t i = 0; i < count;) {
      const auto length = std::min<std::size_t>(count - i, 1 << 20);
      file.read(reinterpret_cast<char*>(data + i),
                static_cast<std::streamsize>(length * sizeof(T)));
      i += length;
    }
    unchanged();
    return digest(data, count * sizeof(T));
  }
};

double sq(double x) { return x * x; }

double distance(XY p, XY q) {
  return sq(double(p.x) - q.x) + sq(double(p.y) - q.y);
}

double lower(XY p, const Box& b) {
  return distance(p, {std::clamp(p.x, b.lo.x, b.hi.x),
                      std::clamp(p.y, b.lo.y, b.hi.y)});
}

double upper(XY p, const Box& b) {
  return std::max(sq(double(p.x) - b.lo.x), sq(double(p.x) - b.hi.x)) +
         std::max(sq(double(p.y) - b.lo.y), sq(double(p.y) - b.hi.y));
}

// As in querygrid, express each binary32 coordinate in units of 2^-149.
// Even opposite finite extremes need fewer than 558 bits for the sum.
Integer units(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  const unsigned exponent = (bits >> 23) & 255;
  Integer mantissa = bits & 0x7fffffU;
  if (exponent) mantissa = (mantissa + 0x800000U) << (exponent - 1);
  return bits >> 31 ? -mantissa : mantissa;
}

Integer squared(XY p, XY q) {
  const Integer x = units(p.x) - units(q.x);
  const Integer y = units(p.y) - units(q.y);
  return x * x + y * y;
}

// All nonzero differences and squares are normal in binary64. The margin
// covers rounding of both distances and the conservative box comparisons.
bool before(XY q, XY a, Id ai, double ad, XY b, Id bi, double bd) {
  if (ad < bd * (1. - pad)) return true;
  if (ad > bd * (1. + pad)) return false;
  if (a.x == b.x && a.y == b.y) return ai < bi;
  const auto x = squared(q, a), y = squared(q, b);
  return x < y || (x == y && ai < bi);
}

class Tree {
  const XY* layout;
  Id leaves = 1;
  std::vector<Point> points;
  std::vector<Box> boxes;

  void build(Id v, Id l, Id r) {
    XY lo = points[l].pos, hi = lo;
    for (Id i = l + 1; i < r; ++i) {
      const XY p = points[i].pos;
      lo.x = std::min(lo.x, p.x);
      lo.y = std::min(lo.y, p.y);
      hi.x = std::max(hi.x, p.x);
      hi.y = std::max(hi.y, p.y);
    }
    boxes[v] = {lo, hi, l, r};
    if (v >= leaves) return;
    const bool x = double(hi.x) - lo.x >= double(hi.y) - lo.y;
    const Id m = l + (r - l) / 2;
    std::nth_element(points.begin() + l, points.begin() + m, points.begin() + r,
      [x](Point p, Point q) {
        const float b = x ? p.pos.x : p.pos.y, c = x ? q.pos.x : q.pos.y;
        return b < c || (b == c && p.id < q.id);
      });
#if defined(_OPENMP) && _OPENMP >= 200805
    if (r - l > 65536) {
      #pragma omp task firstprivate(l,m,v)
      { build(2 * v, l, m); }
      build(2 * v + 1, m, r);
      #pragma omp taskwait
      return;
    }
#endif
    build(2 * v, l, m);
    build(2 * v + 1, m, r);
  }

  // Count rows before the target in (distance, row ID) order. Never
  // include the query itself. Above the cutoff we only need a lower bound.
  int count(Id v, Id qi, const Point& q, const Link& t, int left) const {
    const auto& b = boxes[v];
    if (lower(q.pos, b) > t.d * (1. + pad)) return 0;
    if (upper(q.pos, b) < t.d * (1. - pad))
      return b.end - b.begin - int(qi >= b.begin && qi < b.end);
    if (v >= leaves) {
      int c = 0;
      for (Id i = b.begin; i < b.end; ++i) {
        const Point& z = points[i];
        if (z.id == q.id || z.id == t.id) continue;
        const double d = distance(q.pos, z.pos);
        if (before(q.pos, z.pos, z.id, d, layout[t.id], t.id, t.d)) ++c;
        if (c >= left) break;
      }
      return c;
    }
    const Id first = 2 * v + (qi >= boxes[2 * v].end);
    const int c = count(first, qi, q, t, left);
    if (c >= left) return c;
    return c + count(first ^ 1, qi, q, t, left - c);
  }

 public:
  Tree(const XY* input, Id n) : layout(input), points(n) {
    while (leaves <= n / 64) leaves *= 2;
    boxes.resize(2 * leaves);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (Id i = 0; i < n; ++i) points[i] = {layout[i], i};
#if defined(_OPENMP) && _OPENMP >= 200805
    #pragma omp parallel
    {
      #pragma omp single
      { build(1, 0, n); }
    }
#else
    build(1, 0, n);
#endif
  }

  void evaluate(const Id* graph, Mask* masks, std::uint8_t* scales) const {
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic,128)
#endif
    for (Id leaf = leaves; leaf < 2 * leaves; ++leaf) {
      const auto& b = boxes[leaf];
      for (Id qi = b.begin; qi < b.end; ++qi) {
        const auto& q = points[qi];
        const Id* row = graph + std::size_t(q.id) * k;
        // At least 30 other points lie in this leaf. Any farther link
        // cannot qualify. Count earlier rows globally, across all leaves.
        const double cap = upper(q.pos, b) * (1. + pad);
        std::array<Link, k> candidates;
        int size = 0;
        for (int j = 0; j < k; ++j) {
          const Id id = row[j];
          const double d = distance(q.pos, layout[id]);
          if (d <= cap) candidates[size++] = {d, id, j};
        }
        std::sort(candidates.begin(), candidates.begin() + size,
                  [&](Link p, Link z) {
          return before(q.pos, layout[p.id], p.id, p.d, layout[z.id], z.id, z.d);
        });
        Mask mask = 0;
        int ten = 0, five = 0;
        for (int j = 0; j < size; ++j) {
          const auto& t = candidates[j];
          const int rank = count(1, qi, q, t, k);
          if (rank >= k) break;  // All remaining candidates are farther.
          mask |= Mask(1) << t.slot;
          if (t.slot < 10 && rank < 10) ++ten;
          if (t.slot < 5 && rank < 5) ++five;
        }
        masks[q.id] = mask;
        scales[q.id] = std::uint8_t(ten + 16 * five);
      }
    }
  }
};

// Preserve the order of graph slots. Hash the file before this conversion.
bool validate_row(Id* row, Id i, Id n) {
  std::array<Id, k> sorted;
  for (int j = 0; j < k; ++j) {
    if (row[j] < 1 || row[j] > n || row[j] == i + 1) return false;
    sorted[j] = --row[j];
  }
  std::sort(sorted.begin(), sorted.end());
  return std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
}

void run(Input& layout, Input& graph) {
  const Count n = layout.bytes / sizeof(XY);
  require(layout.bytes % sizeof(XY) == 0 && n >= 31 && n <= 50000000,
          "Expected 31 to 50000000 coordinate pairs");
  require(graph.bytes == n * k * sizeof(Id), "Expected 30 graph IDs per row");
  require(graph.bytes <= std::numeric_limits<std::size_t>::max(),
          "Graph exceeds host address space");
  const auto rows = static_cast<Id>(n);
  const auto entries = static_cast<std::size_t>(n * k);
  std::unique_ptr<XY[]> xy(new XY[rows]);
  const auto layout_hash = layout.read(xy.get(), rows);
  for (Id i = 0; i < rows; ++i)
    require(std::isfinite(xy[i].x) && std::isfinite(xy[i].y),
            "Nonfinite layout coordinates");
  std::unique_ptr<Id[]> ids(new Id[entries]);
  const auto graph_hash = graph.read(ids.get(), entries);
  int invalid = 0;
#ifdef _OPENMP
  #pragma omp parallel for reduction(|:invalid) schedule(static)
#endif
  for (Id i = 0; i < rows; ++i) {
    if (!validate_row(ids.get() + std::size_t(i) * k, i, rows)) invalid = 1;
  }
  require(!invalid, "Expected distinct, in-range, non-self graph IDs");
  std::vector<Mask> masks(rows);
  std::vector<std::uint8_t> scales(rows);
  Tree(xy.get(), rows).evaluate(ids.get(), masks.data(), scales.data());
  layout.unchanged();
  graph.unchanged();
  Count five = 0, ten = 0, thirty = 0, zero = 0;
  for (Id i = 0; i < rows; ++i) {
    five += scales[i] >> 4;
    ten += scales[i] & 15;
    zero += masks[i] == 0;
    for (auto m = masks[i]; m; m &= m - 1) ++thirty;
  }
  const auto mask_hash = digest(masks.data(), masks.size() * sizeof(Mask));
  const auto scales_hash = digest(scales.data(), scales.size());
  std::cout << "{\"rows\":" << n
            << ",\"layout_sha256\":\"" << layout_hash
            << "\",\"graph_sha256\":\"" << graph_hash
            << "\",\"mask_sha256\":\"" << mask_hash
            << "\",\"scales_sha256\":\"" << scales_hash
            << "\",\"overlap5\":" << five
            << ",\"overlap10\":" << ten
            << ",\"overlap30\":" << thirty
            << ",\"zero\":" << zero << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      std::cout << usage << '\n';
      return 0;
    }
    require(argc == 4, usage);
    const std::uint32_t one = 1;
    require(*reinterpret_cast<const unsigned char*>(&one) == 1 &&
                std::fegetround() == FE_TONEAREST,
            "Requires little-endian, round-to-nearest arithmetic");
    const std::string threads(argv[3]);
    require(threads.size() == 1 && threads[0] >= '1' && threads[0] <= '8',
            "Expected a thread limit between 1 and 8");
#ifdef _OPENMP
    omp_set_num_threads(threads[0] - '0');
#endif
    Input layout(argv[1]), graph(argv[2]);
    run(layout, graph);
  } catch (const std::exception& e) {
    std::cerr << "retain: " << e.what() << '\n';
    return 1;
  }
}
