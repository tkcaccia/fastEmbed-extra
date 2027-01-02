#include "resident_tsne_attraction.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

// Reserve address space without backing untouched rows with physical pages.
// A 32-bit alias must fault instead of silently updating a different row.
static_assert(sizeof(std::size_t) >= 8, "Table S8 requires 64-bit addressing");
class SparseLayout {
 public:
  explicit SparseLayout(std::size_t elements)
      : bytes_(elements * sizeof(float)),
        page_size_(static_cast<std::size_t>(sysconf(_SC_PAGESIZE))),
        address_(mmap(nullptr, bytes_, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS
                       | MAP_NORESERVE, -1, 0)) {
    if (address_ == MAP_FAILED) throw std::runtime_error("mmap failed");
    if (page_size_ == 0 || page_size_ == static_cast<std::size_t>(-1)) {
      munmap(address_, bytes_);
      throw std::runtime_error("cannot determine the host page size");
    }
  }

  ~SparseLayout() { munmap(address_, bytes_); }
  SparseLayout(const SparseLayout&) = delete;
  SparseLayout& operator=(const SparseLayout&) = delete;

  float* data() { return static_cast<float*>(address_); }

  void allow(std::size_t first, std::size_t count) {
    if (first > bytes_ / sizeof(float) ||
        count > bytes_ / sizeof(float) - first)
      throw std::out_of_range("layout access outside the reserved range");
    const std::size_t begin = first * sizeof(float);
    const std::size_t page = begin / page_size_ * page_size_;
    const std::size_t last = (first + count) * sizeof(float);
    if (mprotect(static_cast<char*>(address_) + page, last - page,
                 PROT_READ | PROT_WRITE) != 0) {
      throw std::runtime_error("mprotect failed");
    }
  }

 private:
  std::size_t bytes_;
  std::size_t page_size_;
  void* address_;
};

template <int Dimensions, std::uint64_t rows>
void check_attraction() {
  constexpr std::array<std::uint64_t, 2> outgoing{rows - 5000, rows - 2000};
  constexpr std::array<std::uint64_t, 2> incoming{rows - 9000, rows - 2000};
  constexpr std::array<std::uint64_t, 3> targets{
    incoming[0], outgoing[0], outgoing[1]
  };
  constexpr std::array<float, 3> strengths{0.375f, 0.375f, 0.75f};
  const auto source = (rows - 1) * Dimensions;
  SparseLayout points(rows * Dimensions), gradient(rows * Dimensions);
  points.allow(source, Dimensions);
  gradient.allow(source, Dimensions);
  for (int axis = 0; axis < Dimensions; ++axis) {
    points.data()[source + axis] = 0.5f * (axis + 1);
    gradient.data()[source + axis] = -0.25f * (axis + 1);
  }
  std::array<double, Dimensions> expected{};
  for (int axis = 0; axis < Dimensions; ++axis)
    expected[axis] = gradient.data()[source + axis];
  for (std::size_t i = 0; i < targets.size(); ++i) {
    const auto offset = (targets[i] - 1) * Dimensions;
    points.allow(offset, Dimensions);
    std::array<double, Dimensions> difference{};
    double squared = 0.0;
    for (int axis = 0; axis < Dimensions; ++axis) {
      points.data()[offset + axis] = 0.25f * (1 + i) * (1 - axis);
      difference[axis] = points.data()[source + axis] -
                         points.data()[offset + axis];
      squared += difference[axis] * difference[axis];
    }
    for (int axis = 0; axis < Dimensions; ++axis)
      expected[axis] += strengths[i] * difference[axis] / (1.0 + squared);
  }
  resident_tsne_attraction_row<Dimensions>(
    points.data(), gradient.data(), rows - 1, outgoing.data(),
    outgoing.data() + outgoing.size(), incoming.data(),
    incoming.data() + incoming.size(), strengths[0], strengths[2]);
  double max_error = 0.0;
  for (int axis = 0; axis < Dimensions; ++axis) {
    const auto error = std::fabs(gradient.data()[source + axis] - expected[axis]);
    if (!std::isfinite(error) || error > 2e-7)
      throw std::runtime_error("native attraction differs from reference");
    max_error = std::max(max_error, error);
  }
  std::printf("PASS %dD: source row %llu, three wide neighbor IDs, max error %.3g\n",
    Dimensions, static_cast<unsigned long long>(rows), max_error);
}

int main() {
  check_attraction<2, 10000000000ULL>();
  check_attraction<3, 10000000000ULL>();
}
