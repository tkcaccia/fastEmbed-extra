// SPDX-License-Identifier: MIT
#include "tsne_cuda_input.h"
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

template <typename T>
TsneUniformScan inspect(const std::vector<int>& ids,
    const std::vector<T>& d) {
  TsneUniformScan a, b;
  a.scan<T>(ids.data(), d.data(), 3, 2, 0, 2);
  b.scan<T>(ids.data(), d.data(), 3, 2, 2, 3);
  a.merge(b);
  return a;
}

template <typename T>
void checks() {
  std::vector<T> d(6, 0);
  std::vector<int> ids{2, 3, 1, 3, 1, 2};
  auto a = inspect(ids, d);
  assert(a.valid() && a.offset() == 1 && a.self_free());
  ids[5] = 3;
  assert(!inspect(ids, d).self_free());
  for (auto& i : ids) --i;
  assert(!inspect(ids, d).self_free());
  ids[5] = 1;
  a = inspect(ids, d);
  assert(a.valid() && a.offset() == 0 && a.self_free());
  ids[5] = 3;
  assert(!inspect(ids, d).valid());
  ids[5] = -1;
  assert(!inspect(ids, d).valid());
  ids[5] = 1;
  for (T bad : {T(-1), std::numeric_limits<T>::infinity(),
         std::numeric_limits<T>::quiet_NaN()}) {
    d[5] = bad;
    assert(!inspect(ids, d).valid());
  }
}

template <typename T>
std::vector<T> columns(const std::string& file, int n, int k) {
  std::ifstream input(file, std::ios::binary);
  std::vector<T> out(std::size_t(n) * k), row(k);
  for (int i = 0; i < n; ++i) {
    if (!input.read(reinterpret_cast<char*>(row.data()), k * sizeof(T)))
      throw std::runtime_error("short input");
    for (int j = 0; j < k; ++j) out[std::size_t(j) * n + i] = row[j];
  }
  if (input.peek() != EOF) throw std::runtime_error("long input");
  return out;
}

int main(int argc, char** argv) {
  checks<float>();
  checks<double>();
  std::cout << "float and double validation checks passed\n";
  if (argc == 1) return 0;
  assert(argc == 2 && sizeof(int) == 4 && sizeof(float) == 4);
  constexpr int n = 1000000, k = 30;
  auto ids = columns<int>(std::string(argv[1]) + "/input.ids", n, k);
  auto bits = columns<int>(std::string(argv[1]) + "/input.dist", n, k);
  for (int& id : ids) {
    if (id < 0 || id >= n) throw std::runtime_error("invalid zero-based ID");
    ++id;
  }
  TsneUniformScan scan;
  const auto start = std::chrono::steady_clock::now();
  scan.scan<float>(ids.data(), bits.data(), n, k, 0, n);
  const auto end = std::chrono::steady_clock::now();
  assert(scan.valid() && scan.self_free() && scan.offset() == 1);
  std::cout << "1M x 30 single-thread CPU admission seconds "
            << std::chrono::duration<double>(end - start).count() << '\n';
}
