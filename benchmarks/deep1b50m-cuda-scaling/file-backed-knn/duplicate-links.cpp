// SPDX-License-Identifier: MIT
// Count exact, non-self duplicate links after two rank-30 Deep1B fits.
// Run the ordinary graph audit first for ordering and nonzero distances.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Id = std::uint32_t;
using Count = std::uint64_t;
constexpr Id k = 30, dim = 96, block = 8192;
using Row = std::array<float, dim>;
using Key = std::pair<Count, Id>;
static_assert(std::endian::native == std::endian::little && sizeof(Row) == 384);

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Input {
    std::ifstream f;
    explicit Input(const std::string& name) : f(name, std::ios::binary) {
        check(f.good(), "Cannot open input");
    }
    template<class T> void read(T* p, Count n) {
        check(bool(f.read(reinterpret_cast<char*>(p), sizeof(T) * n)),
              "Truncated input");
    }
    void finish() {
        check(f.peek() == std::char_traits<char>::eof() && !f.bad(),
              "Unexpected input length or read error");
    }
};

template<class F> void visit(const char* path, Id n, F process) {
    Input f(path);
    const auto length = std::filesystem::file_size(path);
    const auto payload = Count(n) * sizeof(Row);
    if (length == payload + 8) {
        Id header[2];
        f.read(header, 2);
        check(header[0] == n && header[1] == dim, "Invalid fbin header");
    } else check(length == payload, "Feature length mismatch");
    std::vector<Row> tmp(block);
    for (Id start = 0; start < n; start += block) {
        Id take = std::min(block, n - start);
        f.read(tmp.data(), take);
        for (Id j = 0; j < take; ++j) process(start + j, tmp[j]);
    }
    f.finish();
}

struct Groups {
    std::vector<Id> group, counts{0};
    Groups(const char* path, Id n) : group(n) {
        // A fingerprint only identifies candidates. Compare every coordinate
        // to a representative on the second pass, failing on a collision.
        std::vector<Key> keys(n);
        visit(path, n, [&](Id i, const Row& row) {
            Count h = 14695981039346656037ULL;
            for (float value : row) {
                check(std::isfinite(value), "Invalid feature value");
                Id bits = value == 0 ? 0u : std::bit_cast<Id>(value);
                h = (h ^ bits) * 1099511628211ULL;
            }
            keys[i] = {h, i};
        });
        std::sort(keys.begin(), keys.end());
        for (Id i = 0, end = 0; i < n; i = end) {
            end = i + 1;
            while (end < n && keys[end].first == keys[i].first) ++end;
            if (end == i + 1) continue;
            check(counts.size() < 4000000, "Too many duplicate groups");
            for (Id j = i; j < end; ++j) group[keys[j].second] = counts.size();
            counts.push_back(end - i);
        }
        std::vector<Key>().swap(keys);
        std::vector<Row> representative(counts.size());
        std::vector<Id> seen(counts.size());
        visit(path, n, [&](Id i, const Row& row) {
            Id g = group[i];
            if (!g) return;
            if (seen[g]++ == 0) representative[g] = row;
            else check(representative[g] == row, "Fingerprint collision");
        });
        check(seen == counts, "Group count mismatch");
    }
    Id expected(Id row) const {
        return group[row] ? std::min(k, counts[group[row]] - 1) : 0;
    }
};

struct Graph {
    Input ids, distances;
    std::vector<std::array<Id, k>> neighbors;
    std::vector<std::array<float, k>> values;
    Count returned = 0, missing = 0, partial = 0, absent = 0, ties = 0;
    explicit Graph(const std::string& path)
        : ids(path + "/knn.indices.u32"), distances(path + "/knn.distances.f32"),
          neighbors(block), values(block) {}
    void read(Id take) {
        ids.read(neighbors.data(), take);
        distances.read(values.data(), take);
    }
    Id score(Id row, Id j, const Groups& g) {
        Id count = 0;
        for (Id p = 0; p < k; ++p) {
            Id q = neighbors[j][p];
            check(q && q <= g.group.size() && q - 1 != row, "Invalid or self ID");
            float d = values[j][p];
            check(d >= 0 && std::isfinite(d), "Invalid distance");
            bool same = g.group[row] && g.group[row] == g.group[q - 1];
            check((d == 0) == same, "Incorrect zero-distance label");
            if (d != 0) continue;
            check(p == count, "Zero after a positive distance");
            for (Id z = 0; z < p; ++z)
                check(q != neighbors[j][z], "Repeated zero-distance ID");
            ++count;
        }
        Id total = g.expected(row);
        check(count <= total, "Too many zero distances");
        returned += count;
        missing += total - count;
        partial += count < total;
        absent += count == 0 && total > 0;
        if (g.counts[g.group[row]] > k + 1) ties += total - count;
        return count;
    }
    void print() const {
        std::cout << "{\"returned\":" << returned << ",\"missing_links\":" << missing
                  << ",\"rows_missing_any\":" << partial << ",\"rows_missing_all\":" << absent
                  << ",\"missing_in_larger_ties\":" << ties << "}";
    }
};

int main(int argc, char** argv) try {
    check(argc == 4, "Usage: duplicate-links input.f32 control-fit candidate-fit");
    const auto size = std::filesystem::file_size(std::string(argv[2]) + "/knn.indices.u32");
    const Count rows = size / (k * sizeof(Id));
    check(rows > k && rows <= 50000000 && size == rows * k * sizeof(Id),
          "Expected rank-30 graphs with 31 to 50,000,000 rows");
    Id n = rows;
    Groups g(argv[1], n);
    Graph old(argv[2]), now(argv[3]);
    Count expected = 0, gain = 0, loss = 0, both = 0, tied = 0;
    for (Id start = 0; start < n; start += block) {
        Id take = std::min(n - start, block);
        old.read(take);
        now.read(take);
        for (Id j = 0; j < take; ++j) {
            Id row = start + j;
            Id ref = g.expected(row);
            Id a = old.score(row, j, g), b = now.score(row, j, g);
            expected += ref;
            gain += a < b;
            loss += a > b;
            both += a < ref && b < ref;
            tied += g.counts[g.group[row]] > k + 1;
        }
    }
    for (auto* graph : {&old, &now}) {
        graph->ids.finish();
        graph->distances.finish();
    }
    std::cout << "{\"n\":" << n << ",\"duplicate_groups\":" << g.counts.size() - 1
              << ",\"rows_with_duplicates\":" << std::accumulate(g.counts.begin(), g.counts.end(), Count(0))
              << ",\"max_group_size\":" << *std::max_element(g.counts.begin(), g.counts.end())
              << ",\"more_than_k_duplicates\":" << tied << ",\"expected_links\":" << expected
              << ",\"rows_gained\":" << gain << ",\"rows_lost\":" << loss
              << ",\"rows_missing_in_both\":" << both << ",\"control\":";
    old.print();
    std::cout << ",\"candidate\":";
    now.print();
    std::cout << "}\n";
} catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
}
