// CPU execution only. The staged scalar source has no CUB, NCCL or GPU I/O.
#include "pair-directory.hpp"
#include "umap_fuzzy_union.h"
#include <cfloat>
#include <climits>
#include <iomanip>
#include <numeric>
#include <tuple>

namespace {
using namespace diag;
using std::isfinite;
struct float2 { float x, y; };
float2 make_float2(float a, float b) { return {a,b}; }
struct EmbedParams { int negative_sample_rate = 5; };
struct Dim { unsigned x; };
Dim blockIdx{0}, blockDim{1}, threadIdx{0};
#define __device__
#define __global__
#define __forceinline__ inline
#include "scalar.inc"
#undef __device__
#undef __global__
#undef __forceinline__

constexpr unsigned width = 30, epochs = 200;
const WideScheduledEdge eligible{1.0f / epochs};
struct Arc {
    WideEdgeKey key;
    float weight;
    bool operator<(const Arc& rhs) const { return key < rhs.key; }
};
using Arcs = std::vector<Arc>;

void check_cutoffs() {
    constexpr float boundary = 1e-6f;
    const float w[] = {std::nextafter(boundary, 0.f), boundary,
                       std::nextafter(boundary, 1.f)};
    const WideKeptWeight keep{w};
    ensure(!keep(0) && !keep(1) && keep(2), "CSR cutoff");
    const float q = eligible.minimum;
    ensure(!eligible(std::nextafter(q, 0.f)) && eligible(q) &&
           eligible(std::nextafter(q, 1.f)), "eligibility cutoff");
    ensure(!positive_samples_this_epoch_umap_schedule(1.f, 0) &&
            positive_samples_this_epoch_umap_schedule(1.f, 1) == 1 &&
            !positive_samples_this_epoch_umap_schedule(1.f / q, epochs - 1) &&
            positive_samples_this_epoch_umap_schedule(1.f / q, epochs) == 1 &&
            !positive_samples_this_epoch_umap_schedule(2.f, 1) &&
            positive_samples_this_epoch_umap_schedule(2.f, 2) == 1,
            "first positive epoch");
    ensure(umap_fuzzy_union(1.f, 0.00001f) == 1.f &&
           umap_fuzzy_union(0.75e-6f, 0.75e-6f) > boundary,
           "prune after reciprocal union");
}

// Decode each packed tile once, retaining both orientations.
Arcs pairs(const Graph& g, U64& dropped, U64& crossing) {
    Arcs out;
    out.reserve(2 * g.pairs);
    std::size_t tile = 0;
    g.chunks([&](U64 pos, U64* buf, U64 len) {
        for (U64 i = 0; i < len; ++i) {
            if (pos + i >= g.blocks[tile].first + g.blocks[tile].count) ++tile;
            const auto& b = g.blocks.at(tile);
            const unsigned head = b.a + (buf[i] & 65535);
            const unsigned tail = b.b + ((buf[i] >> 16) & 65535);
            unsigned bits = buf[i] >> 32;
            float w;
            std::memcpy(&w, &bits, 4);
            if (!(w > 1.e-6f)) { dropped += 2; continue; }
            if (b.a != b.b) crossing += 2;
            out.push_back({wide_edge_key(head, tail), w});
            out.push_back({wide_edge_key(tail, head), w});
        }
    });
    std::sort(out.begin(), out.end());
    return out;
}

Arcs resident(const Graph& g) {
    const auto ptr = load<unsigned>(g.root / "offsets", g.n + 1);
    const auto ids = load<unsigned>(g.root / "neighbors", ptr.back());
    const auto w = load<float>(g.root / "weights", ptr.back());
    ensure(ptr.front() == 0 && std::is_sorted(ptr.begin(), ptr.end()), "row offsets");
    Arcs out;
    out.reserve(ptr.back());
    for (unsigned r = 0; r < g.n; ++r) {
        for (unsigned j = ptr[r]; j < ptr[r+1]; ++j) {
            ensure(ids[j] != r && ids[j] < g.n, "resident ID range");
            out.push_back({wide_edge_key(r, ids[j]), w[j]});
        }
    }
    if (!std::is_sorted(out.begin(), out.end())) std::sort(out.begin(), out.end());
    return out;
}

// Invoke the real scalar membership, record, fuzzy-union and filter
// bodies. Simulate individual threads, replacing device sort with std::sort.
Arcs scalar(const Graph& g) {
    const std::size_t count = g.n * width;
    std::vector<int> ids(count);
    std::vector<float> distances(count);
    long double sum = 0;
    {
        const auto raw = load<int>(g.root / "raw.indices.u32", count);
        const auto values = load<float>(g.root / "raw.distances.f32", count);
        for (unsigned j = 0; j < width; ++j) for (unsigned i = 0; i < g.n; ++i) {
            ids[j*g.n+i] = raw[i*width+j];
            distances[j*g.n+i] = values[i*width+j];
            sum += distances[j*g.n+i];
        }
    }
    std::vector<float2> parameters(g.n);
    std::vector<WideEdgeKey> keys(2 * count);
    std::vector<float> weights(2 * count);
    for (const bool incoming : {true, false}) {
        const auto start = incoming ? 0 : count;
        for (blockIdx.x = 0; blockIdx.x < g.n; ++blockIdx.x)
            wide_directed_records(0, g.n, g.n, width, ids.data(), distances.data(),
                std::log2(width), double(sum / count), keys.data() + start,
                weights.data() + start, 1, incoming, parameters.data());
    }
    {
        std::vector<unsigned> order(2 * count);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
            [&](unsigned i, unsigned j) { return keys[i] < keys[j]; });
        const auto old_keys = keys;
        const auto old_weights = weights;
        for (unsigned i = 0; i < 2 * count; ++i) {
            keys[i] = old_keys[order[i]];
            weights[i] = old_weights[order[i]];
        }
    }
    Arcs out;
    const WideKeptWeight keep{weights.data()};
    out.reserve(2 * g.pairs);
    for (blockIdx.x = 0; blockIdx.x < 2 * count; ++blockIdx.x) {
        wide_fuzzy_union(2 * count, keys.data(), weights.data());
        if (keep(blockIdx.x)) out.push_back({keys[blockIdx.x], weights[blockIdx.x]});
    }
    return out;
}

// Epoch indices are zero-based. An eligible edge at exactly 1/200 is
// visited, yet cannot fire before epoch 200, outside a 0..199 fit.
struct Event {
    unsigned epoch = epochs;
    int negatives = 0;
    bool operator==(const Event& e) const {
        return epoch == e.epoch && negatives == e.negatives;
    }
};
Event first(float w) {
    if (!eligible(w)) return {};
    const float period = 1.f / w;
    const auto t = static_cast<unsigned>(std::ceil(period));
    for (auto k = std::max(1u, t - 1); k < std::min(epochs, t + 2); ++k) {
        if (positive_samples_this_epoch_umap_schedule(period, k)) {
            return {k, negative_samples_this_epoch_umap_schedule(
                period, EmbedParams{}, k)};
        }
    }
    return {};
}
}  // namespace

int main(int argc, char** argv) try {
    ensure(argc == 4, "usage: check directory rows result.json");
    check_cutoffs();
    const Graph g(argv[1], std::stoul(argv[2]));
    g.audit();
    U64 dropped = 0, cross = 0;
    const Arcs p = pairs(g, dropped, cross), r = resident(g), s = scalar(g);
    std::cout << "Packed retained " << p.size() << ", resident " << r.size()
              << ", scalar " << s.size() << std::endl;
    ensure(dropped && cross && p.size() == r.size() && p.size() == s.size(),
        "retained edge count or fixture coverage");
    U64 mismatch = 0, visits = 0, activated = 0, first_epoch = 0;
    U64 draws = 0, accepted = 0, different = 0, eligibility = 0;
    double error = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const auto key = p[i].key;
        ensure(key == r[i].key && key == s[i].key &&
            (!i || p[i-1].key < key), "different or duplicate retained endpoints");
        const float a = p[i].weight, b = r[i].weight, c = s[i].weight;
        mismatch += a != b || a != c;
        error = std::max({error, std::abs(double(a) - b), std::abs(double(a) - c)});
        eligibility += eligible(a) != eligible(b) || eligible(a) != eligible(c);
        visits += eligible(a);
        const Event at = first(a);
        different += !(at == first(b) && at == first(c));
        activated += at.epoch < epochs;
        if (at.epoch != 1) continue;
        ++first_epoch;
        const unsigned head = key >> 32, tail = key & 0xffffffffu;
        for (int j = 0; j < at.negatives; ++j) {
            const auto id = deterministic_vertex(g.n, 42, 1, head, tail, j);
            ++draws;
            accepted += id != head && id != tail;
        }
    }
    ensure(draws && accepted && first_epoch && activated > first_epoch &&
        visits < p.size(), "missing positive, negative or ineligible edge fixture");
    std::ofstream output(argv[3]);
    output << std::setprecision(17) << "{\n"
        << "  \"execution\": \"CPU only, CUDA scalar source with host sort\",\n"
        << "  \"rows\": " << g.n << ", \"k\": 30, \"tiles\": 3,\n"
        << "  \"stored_directed\": " << 2*g.pairs << ",\n"
        << "  \"pruned_directed\": " << dropped << ",\n"
        << "  \"identical_endpoint_pairs_directed\": " << p.size() << ",\n"
        << "  \"cross_tile_directed\": " << cross << ",\n"
        << "  \"different_weight_rows_directed\": " << mismatch << ",\n"
        << "  \"max_absolute_weight_error\": " << error << ",\n"
        << "  \"eligibility_mismatches\": " << eligibility << ",\n"
        << "  \"eligible_directed\": " << visits << ",\n"
        << "  \"first_event_mismatches\": " << different << ",\n"
        << "  \"active_within_epochs_0_to_199\": " << activated << ",\n"
        << "  \"active_at_epoch_1\": " << first_epoch << ",\n"
        << "  \"epoch_1_negative_draws\": " << draws << ",\n"
        << "  \"epoch_1_negatives_excluding_endpoints\": " << accepted << ",\n"
        << "  \"cutoff_boundary_cases\": \"pass\"\n}\n";
    output.close();
    ensure(bool(output), "could not write audit");
    ensure(!mismatch && !eligibility && !different, "weight or schedule mismatch");
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
