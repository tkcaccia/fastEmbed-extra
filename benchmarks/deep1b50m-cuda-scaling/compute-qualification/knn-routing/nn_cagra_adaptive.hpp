#ifndef FAISSR_NN_CAGRA_ADAPTIVE_HPP
#define FAISSR_NN_CAGRA_ADAPTIVE_HPP
#include "nn_cagra_merge.hpp"
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>

namespace faissr {
struct CagraRouting {
  int n, p, cards;
  double margin;
  std::vector<double> centers, prices;
  std::vector<unsigned char> masks;
  std::vector<int> sizes, start, mapping;

  CagraRouting(int n_, int p_, int g, double cutoff,
      std::vector<double> c, std::vector<double> b)
    : n(n_), p(p_), cards(g), margin(cutoff),
      centers(std::move(c)), prices(std::move(b)) {
    if (n < 1 || p < 1 || cards < 2 || cards > 8 ||
        centers.size() != std::size_t(p)*cards || prices.size() != std::size_t(g) ||
        !std::isfinite(margin) || margin < 0)
      throw std::invalid_argument("Invalid adaptive CAGRA routing geometry");
  }

  // A row has one reference owner, and one or more query destinations.
  template<class Read> void plan(const Read& read, int batch, int min_rows) {
    if (batch < 1 || min_rows < 1)
      throw std::invalid_argument("Invalid adaptive CAGRA dimensions");
    std::vector<float> buf(std::size_t(batch)*p);
    std::vector<unsigned char> owner(n);
    masks.resize(n);
    sizes.assign(cards, 0);
    for (int begin = 0; begin < n;) {
      const int count = std::min(batch, n-begin);
      read(begin,count,buf.data());
      for (int i = 0; i < count; ++i) {
        double delta[8], score[8];
        int best = 0;
        for (int g = 0; g < cards; ++g) {
          double d = 0;
          for (int j = 0; j < p; ++j) {
            const double z = buf[std::size_t(i)*p+j] -
              centers[std::size_t(g)*p+j];
            d += z*z;
          }
          delta[g] = d;
          score[g] = d + prices[g];
          if (!std::isfinite(score[g]))
            throw std::runtime_error("Non-finite adaptive CAGRA score");
          if (score[g] < score[best]) best = g;
        }
        owner[begin+i] = best;
        ++sizes[best];
        unsigned char mask = 0;
        for (int g = 0; g < cards; ++g)
          if ((score[g]-score[best])/std::max(1.e-12,delta[best]) <= margin)
            mask |= static_cast<unsigned char>(1u << g);
        masks[begin+i] = mask;
      }
      begin += count;
    }
    start.resize(cards);
    int next = 0;
    for (int g = 0; g < cards; ++g) {
      if (sizes[g] < min_rows)
        throw std::runtime_error("Adaptive CAGRA shard below minimum size");
      start[g] = next;
      next += sizes[g];
    }
    auto cursor = start;
    mapping.resize(n);
    for (int i = 0; i < n; ++i) mapping[cursor[owner[i]]++] = i;
  }

  template<class Search>
  CagraBatch query(int g, int first, int count, const float* points,
      int width, const Search& search, int& work) const {
    if (g < 0 || g >= cards || first < 0 || count <= 0 || count > n-first ||
        width < 1 || !points || mapping.size() != std::size_t(n))
      throw std::invalid_argument("Invalid adaptive CAGRA query");
    std::vector<int> selected;
    selected.reserve(count);
    for (int i = 0; i < count; ++i)
      if (masks[first+i] & (1u<<g)) selected.push_back(i);
    CagraBatch result;
    const auto cells = std::size_t(count)*width;
    result.ids.assign(cells,-1);
    result.distances.resize(cells);
    if (selected.empty()) return result;
    std::vector<float> x(selected.size()*p);
    for (std::size_t i = 0; i < selected.size(); ++i)
      std::copy_n(points+std::size_t(selected[i])*p,p,x.data()+i*p);
    const int rows = static_cast<int>(selected.size());
    auto local = search(x.data(),rows);
    if (local.ids.size() != selected.size()*width ||
        local.distances.size() != local.ids.size())
      throw std::runtime_error("Incomplete adaptive CAGRA result");
    work += rows;
    for (std::size_t i = 0; i < selected.size(); ++i)
      for (int j = 0; j < width; ++j) {
        auto at = i*width+j;
        const auto id = local.ids[at];
        if (id == -1) continue;
        if (id < 0 || id >= sizes[g])
          throw std::runtime_error("Invalid adaptive CAGRA local ID");
        const auto pos = std::size_t(selected[i])*width+j;
        result.ids[pos] = mapping[start[g]+id];
        result.distances[pos] = local.distances[at];
      }
    return result;
  }
};
}
#endif
