#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bounds = std::array<double, 4>; // x low, x high, y low, y high
using Point = std::array<double, 2>;

std::uint64_t jitter(std::uint64_t i) {
  // Fixed SplitMix64 finalizer. Each row stratum supplies one independent draw.
  i += 0x9e3779b97f4a7c15ULL;
  i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ULL;
  i = (i ^ (i >> 27)) * 0x94d049bb133111ebULL;
  return i ^ (i >> 31);
}

std::uint64_t sample_row(std::uint64_t i, std::uint64_t rows, std::uint64_t count) {
  // Use quotient and remainder to avoid multiplying a global row count.
  const auto base = rows / count, remainder = rows % count;
  const auto start = i * base + std::min(i, remainder);
  return start + jitter(i) % (base + (i < remainder));
}

double percentile(std::vector<double>& values, double p) {
  std::sort(values.begin(), values.end());
  const double rank = p * (values.size() - 1);
  const auto lo = static_cast<std::size_t>(rank);
  return values[lo] + (rank - lo) * (values[std::min(lo + 1, values.size() - 1)] - values[lo]);
}

double radius_squared(double x, double y, const Point& center) {
  const double dx = x - center[0], dy = y - center[1];
  return dx * dx + dy * dy;
}

template<class Visitor>
void scan_coordinates(std::uint64_t rows, Visitor visit) {
  std::vector<float> block(262144 * 2);
  for (std::uint64_t first = 0; first < rows;) {
    const auto count = std::min<std::uint64_t>(block.size() / 2, rows - first);
    std::cin.read(reinterpret_cast<char*>(block.data()), count * 8);
    if (!std::cin) throw std::runtime_error("Truncated coordinate file");
    for (std::size_t i = 0; i < count; ++i) {
      const double x = block[2 * i], y = block[2 * i + 1];
      if (!std::isfinite(x) || !std::isfinite(y))
        throw std::runtime_error("Nonfinite coordinate at row " +
                                 std::to_string(first + i + 1));
      visit(first + i, x, y);
    }
    first += count;
  }
  if (std::cin.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("Coordinate file has trailing bytes");
}

void summarize(std::uint64_t rows) {
  constexpr auto infinity = std::numeric_limits<double>::infinity();
  Bounds extent{infinity, -infinity, infinity, -infinity};
  std::uint64_t zeros = 0, zero_suffix = 0, next = 0;
  const auto sample_count = std::min<std::uint64_t>(rows, 8192);
  std::uint64_t selected = sample_row(0, rows, sample_count);
  std::vector<Point> sample;
  sample.reserve(sample_count);
  scan_coordinates(rows, [&](std::uint64_t row, double x, double y) {
    extent[0] = std::min(extent[0], x);
    extent[1] = std::max(extent[1], x);
    extent[2] = std::min(extent[2], y);
    extent[3] = std::max(extent[3], y);
    if (x == 0 && y == 0) {
      ++zeros;
      ++zero_suffix;
    } else {
      zero_suffix = 0;
    }
    if (row == selected) {
      sample.push_back({x, y});
      ++next;
      selected = next < sample_count ? sample_row(next, rows, sample_count) : rows;
    }
  });

  std::vector<double> values(sample.size());
  Point center;
  for (std::size_t axis = 0; axis < center.size(); ++axis) {
    std::transform(sample.begin(), sample.end(), values.begin(),
                   [&](const Point& point) { return point[axis]; });
    center[axis] = percentile(values, 0.5);
  }
  std::transform(sample.begin(), sample.end(), values.begin(),
                 [&](const Point& point) {
                   return std::sqrt(radius_squared(point[0], point[1], center));
                 });
  const double q99 = percentile(values, 0.99);
  std::cout << std::setprecision(17)
            << "{\"extent\":[" << extent[0] << ',' << extent[1] << ','
            << extent[2] << ',' << extent[3] << "],\"sample_center\":["
            << center[0] << ',' << center[1] << "],\"sample_radius_q99\":" << q99
            << ",\"sample_rows\":" << sample_count << ",\"zero_rows\":" << zeros
            << ",\"trailing_zero_rows\":" << zero_suffix << "}\n";
}

void density_counts(std::uint64_t rows, int side, const Bounds& extent, const Point& center,
                    double q99, const std::string& output) {
  if (!(extent[0] < extent[1] && extent[2] < extent[3]))
    throw std::runtime_error("Degenerate density bounds");
  const double x_scale = side / (extent[1] - extent[0]);
  const double y_scale = side / (extent[3] - extent[2]);
  std::vector<std::uint64_t> counts(static_cast<std::size_t>(side) * side, 0);
  const double twice_squared_q99 = 4 * q99 * q99;
  const double fourfold_squared_q99 = 16 * q99 * q99;
  double maximum_radius_squared = -1;
  std::uint64_t farthest_row = 0, beyond_twice = 0, beyond_fourfold = 0;
  Point farthest;
  scan_coordinates(rows, [&](std::uint64_t i, double x, double y) {
    if (x < extent[0] || x > extent[1] || y < extent[2] || y > extent[3])
      throw std::runtime_error("Full extent lost a coordinate");
    const auto column = std::min(side - 1, static_cast<int>((x - extent[0]) * x_scale));
    const auto row = std::min(side - 1, static_cast<int>((y - extent[2]) * y_scale));
    ++counts[static_cast<std::size_t>(row) * side + column];
    const double r2 = radius_squared(x, y, center);
    if (r2 > maximum_radius_squared) {
      maximum_radius_squared = r2;
      farthest_row = i + 1;
      farthest = {x, y};
    }
    if (q99 > 0) {
      beyond_twice += r2 > twice_squared_q99;
      beyond_fourfold += r2 > fourfold_squared_q99;
    }
  });
  std::ofstream file(output, std::ios::binary);
  file.write(reinterpret_cast<const char*>(counts.data()), counts.size() * sizeof(counts[0]));
  file.close();
  if (!file) throw std::runtime_error("Unable to write density grid");

  std::cout << std::setprecision(17)
            << "{\"farthest_row_one_based\":" << farthest_row
            << ",\"farthest_coordinates\":[" << farthest[0] << ',' << farthest[1]
            << "],\"maximum_radius\":" << std::sqrt(maximum_radius_squared)
            << ",\"rows_beyond_twice_q99\":";
  if (q99 > 0) std::cout << beyond_twice;
  else std::cout << "null";
  std::cout << ",\"rows_beyond_fourfold_q99\":";
  if (q99 > 0) std::cout << beyond_fourfold;
  else std::cout << "null";
  std::cout << "}\n";
}
} // namespace

int main(int argc, char** argv) {
  try {
    const std::uint32_t endian = 1;
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1)
      throw std::runtime_error("Expected a little-endian system");
    std::ios::sync_with_stdio(false);
    if (argc != 3 && argc != 12) throw std::runtime_error("Expected bounds or count mode");
    const std::string mode = argv[1];
    const auto rows = std::stoull(argv[2]);
    if (rows == 0 || rows > std::numeric_limits<std::uint64_t>::max() / 8)
      throw std::runtime_error("Invalid coordinate row count");
    if (mode == "bounds" && argc == 3) {
      summarize(rows);
    } else if (mode == "count" && argc == 12) {
      const int side = std::stoi(argv[3]);
      if (side < 16 || side > 2048) throw std::runtime_error("Invalid grid size");
      const Bounds extent{std::stod(argv[4]), std::stod(argv[5]),
                          std::stod(argv[6]), std::stod(argv[7])};
      const Point center{std::stod(argv[8]), std::stod(argv[9])};
      const double q99 = std::stod(argv[10]);
      if (!std::isfinite(center[0]) || !std::isfinite(center[1]) ||
          !std::isfinite(q99) || q99 < 0)
        throw std::runtime_error("Invalid coordinate diagnostic bounds");
      density_counts(rows, side, extent, center, q99, argv[11]);
    } else {
      throw std::runtime_error("Invalid processing mode");
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
