// This diagnostic uses the production edge, schedule, delta and NCCL kernels.
// The only change to the schedule is the number of cross-device exchanges.
#include "local-plan.hpp"
#define FAST_BENCH_HELPERS
#if __has_include("split.cu")
#include "split.cu"
#else
#include "../../compute-qualification/blocks/split.cu"
#endif

namespace bench {
#if __has_include("pair-kernel.cuh")
#include "pair-kernel.cuh"
#else
#include "../../compute-qualification/blocks/pair-kernel.cuh"
#endif
using diag::ensure;
using diag::Block;
using diag::U64;
constexpr U64 memory_limit = 12ull << 30;
constexpr U64 chunk = 1ull << 19;

struct Shard {
  int rank;
  U64 pairs, blocks;
  Block* dir = nullptr;
  uint2* data = nullptr;
  U64 written = 0;
  std::vector<U64> batch;

  Shard(int r, int ranks, const diag::Graph& g, const local::Plan& p)
      : rank(r), pairs(p.count[r]), blocks(p.blocks[r]) {
    std::vector<Block> list;
    list.reserve(blocks);
    U64 off = 0;
    for (std::size_t j = 0; j < g.blocks.size(); ++j) {
      if (p.owner[j] != rank) continue;
      auto b = g.blocks[j];
      b.first = static_cast<unsigned>(off);
      list.push_back(b);
      off += b.count;
    }
    ensure(off == pairs && list.size() == blocks, "local directory");
    batch.reserve(chunk);
    gpu(cudaSetDevice(r));
    std::size_t free, total;
    gpu(cudaMemGetInfo(&free, &total));
    ensure(local::reserved(g.n, ranks, pairs, blocks) <=
           std::min<U64>(free, memory_limit), "per-device budget");
    try {
      gpu(cudaMalloc(&data, 8 * pairs));
      gpu(cudaMalloc(&dir, blocks * sizeof(Block)));
      gpu(cudaMemcpy(dir, list.data(), blocks * sizeof(Block),
                     cudaMemcpyHostToDevice));
    } catch (...) {
      if (dir) cudaFree(dir);
      if (data) cudaFree(data);
      throw;
    }
  }
  Shard(const Shard&) = delete;
  Shard& operator=(const Shard&) = delete;
  ~Shard() {
    cudaSetDevice(rank);
    if (dir) cudaFree(dir);
    if (data) cudaFree(data);
  }
  void flush() {
    ensure(written + batch.size() <= pairs, "shard upload would overflow");
    if (batch.empty()) return;
    gpu(cudaSetDevice(rank));
    gpu(cudaMemcpy(data + written, batch.data(), 8 * batch.size(),
                   cudaMemcpyHostToDevice));
    written += batch.size();
    batch.clear();
  }
  void push(const U64* x, std::size_t count) {
    if (batch.size() + count > chunk) flush();
    batch.insert(batch.end(), x, x + count);
  }
};
using Shards = std::vector<std::unique_ptr<Shard>>;

void upload(const diag::Graph& g, const local::Plan& plan, Shards& shards) {
  std::size_t j = 0;
  g.chunks([&](U64 head, const U64* words, U64 length) {
    for (U64 i = 0; i < length;) {
      const auto& b = g.blocks.at(j);
      const U64 end = U64(b.first) + b.count;
      ensure(b.first <= head + i && head + i < end, "pair index");
      const auto count = std::min(length - i, end - (head + i));
      shards[plan.owner[j]]->push(words + i, count);
      i += count;
      if (head + i == end) ++j;
    }
  });
  ensure(j == g.blocks.size(), "missing graph blocks");
  for (auto& sh : shards) {
    sh->flush();
    ensure(sh->written == sh->pairs, "upload coverage");
  }
}

// Only the rank owning a coordinate applies its pending partial sum here.
// Every other rank keeps its deltas for that coordinate until reduce-scatter.
// This preserves all remote contributions. No private copy of y is required.
void advance_owner(MassiveUmapMultiCudaContext* c, int r) {
  const auto stream = c->upload_streams[r];
  const auto n = c->block_rows;
  const U64 first = 2ull * n * r;
  auto* dst = c->workers[r]->layout + first;
  auto* partial = c->deltas[r] + first;
  apply_fixed_delta_layout_kernel<2><<<(n - 1) / 256 + 1, 256, 0, stream>>>(
      dst, partial, n, 16.f, c->delta_scale);
  gpu(cudaGetLastError());
  gpu(cudaMemsetAsync(partial, 0, 2ull * n * sizeof(*partial), stream));
}

void optimize(const diag::Graph& graph, const std::vector<float>& init,
              const Shards& shards, const fs::path& out, int epochs,
              const local::Case& run) {
  const auto name = run.name();
  const auto dst = out / (name + ".f32");
  const auto tmp = out / (name + ".partial");
  ensure(!fs::exists(dst) && !fs::exists(tmp), "refusing overwrite");
  std::vector<int> dev(shards.size());
  std::iota(dev.begin(), dev.end(), 0);
  const int ranks = static_cast<int>(dev.size());
  const auto ab = fastembedr_umap_curve(.1);
  const auto setup = Tick::now();
  gpu(cudaSetDevice(0));
  auto* c = static_cast<MassiveUmapMultiCudaContext*>(
    fastembedr_massive_umap_multigpu_create(graph.n, 2, 1, 200, 5, 1,
       ab.first, ab.second, 1, 1, run.seed, dev.data(), ranks, graph.scale,
       nullptr, memory_limit));
  if (!c) check(1);
  std::unique_ptr<void, decltype(&fastembedr_massive_umap_multigpu_destroy)>
    owned(c, fastembedr_massive_umap_multigpu_destroy);
  check(fastembedr_massive_umap_multigpu_upload(c, 0, graph.n, init.data()));
  for (int r : dev) {
    gpu(cudaSetDevice(r));
    gpu(cudaDeviceSynchronize());
  }
  const double setup_s = std::chrono::duration<double>(Tick::now() - setup).count();
  std::cout << "BEGIN " << name << " " << now() << std::endl;
  auto t = Tick::now();
  int exchanges = 0;
  for (int epoch = 0; epoch < epochs; ++epoch) {
    for (int part = 0; part < run.parts; ++part) {
      if (!part || run.exchange(part - 1))
        check(fastembedr_massive_umap_multigpu_start_epoch(c));
      for (int r : dev) {
        const auto& sh = *shards[r];
        auto* w = c->workers[r];
        gpu(cudaSetDevice(r));
        pairs_step<<<sh.blocks, 256, 0, c->upload_streams[r]>>>(
            w->layout, c->deltas[r], sh.dir, sh.data, w->params,
            epoch, c->delta_scale, run.parts, part);
        gpu(cudaGetLastError());
        if (!run.exchange(part)) advance_owner(c, r);
      }
      if (run.exchange(part)) {
        check(fastembedr_massive_umap_multigpu_finish_epoch(c));
        ++exchanges;
      }
    }
  }
  const double seconds = std::chrono::duration<double>(Tick::now() - t).count();
  std::cout << "END " << name << " " << now() << std::endl;
  ensure(exchanges == epochs * run.barriers, "schedule coverage");
  for (int r : dev) {
    std::cout << "RANK " << name << " " << r << " " << shards[r]->pairs;
    for (double v : c->clocks[r].seconds) std::cout << " " << v;
    std::cout << std::endl;
  }
  std::cout << "WORK " << name << " " << epochs * run.parts << " "
            << exchanges << " " << local::logical_exchange(graph.n, ranks,
               epochs, run.barriers) << " " << setup_s << std::endl;
  std::vector<float> y(2ull * graph.n);
  check(fastembedr_massive_umap_multigpu_download(c, 0, graph.n, y.data()));
  U64 boundaries = 0;
  for (auto x : y) {
    ensure(std::isfinite(x) && std::abs(x) <= 16.f, "coordinate bounds");
    boundaries += std::abs(x) == 16.f;
  }
  std::ofstream f(tmp, std::ios::binary);
  f.write(reinterpret_cast<char*>(y.data()), y.size() * sizeof(float));
  f.close();
  ensure(bool(f), "output write");
  fs::rename(tmp, dst);
  std::cout << "BOUNDARY " << name << " " << boundaries << std::endl;
  std::cout << "OK " << name << " " << graph.n << " " << 2 * graph.pairs
            << " " << epochs << " " << seconds << std::endl;
}

void local_run(int argc, char** argv) {
  ensure(argc >= 9, "graph init out n epochs --cards=N owner|ordinal cases...");
  const int n = local::number(argv[4]);
  const int epochs = local::number(argv[5]);
  const std::string_view cards(argv[6]), placement(argv[7]);
  ensure(cards.substr(0, 8) == "--cards=", "missing --cards");
  const int ranks = local::number(cards.substr(8));
  ensure(local::supported(ranks) && epochs > 0 && epochs <= 200, "schedule");
  ensure(placement == "owner" || placement == "ordinal", "placement");
  std::vector<local::Case> cases;
  for (int i = 8; i < argc; ++i) {
    local::Case item(argv[i]);
    for (const auto& old : cases)
      ensure(old.name() != item.name(), "duplicate case");
    cases.push_back(item);
  }
  ensure(fs::is_directory(argv[3]), "missing output directory");
  const auto begin = Tick::now();
  diag::Graph graph(argv[1], n);
  graph.audit();
  const auto init = read<float>(argv[2], 2ull * n);
  for (auto x : init) ensure(std::isfinite(x), "nonfinite start");
  const double audit_s = std::chrono::duration<double>(Tick::now() - begin).count();
  int visible = 0;
  gpu(cudaGetDeviceCount(&visible));
  ensure(visible >= ranks, "missing cards");
  const auto start = Tick::now();
  local::Plan plan(n, ranks, graph.blocks, graph.pairs, placement == "owner");
  Shards shards;
  for (int r = 0; r < ranks; ++r)
    shards.emplace_back(std::make_unique<Shard>(r, ranks, graph, plan));
  upload(graph, plan, shards);
  const double prep_s = std::chrono::duration<double>(Tick::now() - start).count();
  std::cout << std::fixed << std::setprecision(6) << "PLACEMENT " << placement
            << " " << ranks << " " << graph.pairs << " " << audit_s << " "
            << prep_s << std::endl;
  for (const auto& run : cases)
    optimize(graph, init, shards, argv[3], epochs, run);
}
} // namespace bench

int main(int argc, char** argv) try {
  bench::local_run(argc, argv);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
