// Resident Figure 6 graph audit. Compile once before starting any fit timers.
// [[Rcpp::plugins(openmp)]]
#include <Rcpp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
const int* payload(SEXP matrix, int n, int k, const char* name) {
    const auto count = static_cast<R_xlen_t>(n) * k;
    if (TYPEOF(matrix) != INTSXP || !Rf_isMatrix(matrix) ||
        Rf_nrows(matrix) != n || Rf_ncols(matrix) != k ||
        XLENGTH(matrix) != count)
        Rcpp::stop("Unexpected %s dimensions, length or storage type", name);
    return INTEGER(matrix);
}

// No R API calls or allocations on worker threads. Zero is an empty slot,
// since all valid row IDs are positive. Linear probing resolves collisions.
int check_row(const int* ids, const int* bits, int n, int k, int row) {
    std::array<int, 64> seen{};
    float previous = 0;
    for (int rank = 0; rank < k; ++rank) {
        const auto at = static_cast<std::size_t>(rank) * n + row;
        const int id = ids[at];
        if (id < 1 || id > n) return 1;
        if (id == row + 1) return 2;
        auto slot = (static_cast<std::uint32_t>(id) * 2654435761u) >> 26;
        while (seen[slot] != 0) {
            if (seen[slot] == id) return 3;
            slot = (slot + 1u) & 63u;
        }
        seen[slot] = id;
        float distance;
        std::memcpy(&distance, bits + at, sizeof(distance));
        if (!std::isfinite(distance) || distance < 0) return 4;
        if (distance < previous) return 5;
        previous = distance;
    }
    return 0;
}
}  // namespace

// [[Rcpp::export]]
bool validate_resident_knn_cpp(SEXP indices, SEXP distances, int n, int k,
                               int workers) {
    static_assert(sizeof(int) == 4 && sizeof(float) == 4 &&
        std::numeric_limits<float>::is_iec559, "32-bit storage is required");
    if (k < 1 || k > 32 || n <= k || workers < 1 || workers > 8)
        Rcpp::stop("Invalid Figure 6 graph shape or worker count");
    if (!Rf_isS4(distances) || !Rf_inherits(distances, "float32"))
        Rcpp::stop("Expected a float32 distance matrix");
    const Rcpp::S4 d(distances);
    const int* ids = payload(indices, n, k, "neighbor ID");
    const int* bits = payload(d.slot("Data"), n, k, "distance");
    int first = n;
    #pragma omp parallel for num_threads(workers) schedule(static) reduction(min:first)
    for (int row = 0; row < n; ++row) {
        if (row < first && check_row(ids, bits, n, k, row) != 0)
            first = row;
    }
    if (first != n) {
        const char* reasons[] = {"", "out-of-range ID", "self ID", "duplicate ID",
            "invalid distance", "unsorted distances"};
        Rcpp::stop("KNN row %d has %s", first + 1,
            reasons[check_row(ids, bits, n, k, first)]);
    }
    return true;
}
