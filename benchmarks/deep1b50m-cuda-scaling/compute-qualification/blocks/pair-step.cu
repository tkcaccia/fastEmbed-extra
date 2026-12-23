// Standalone comparison. Keep the graph packed and read each undirected
// edge once per epoch. The split is by contiguous ranges inside each tile.
// Both directions of an edge use the same snapshot and distinct RNG keys.
#include "pair-directory.hpp"
#define FAST_BENCH_HELPERS
#include "split.cu"
namespace bench {
#include "pair-shards.cuh"
#include "pair-kernel.cuh"
void pair_run(int argc,char** argv) {
  if(argc<7) throw std::runtime_error("dir init out n prefix_epochs seed:groups...");
  int n=std::stoi(argv[4]),steps=std::stoi(argv[5]);
  diag::Graph graph(argv[1],n);
  diag::ensure(steps>0 && steps<=200,"prefix");
  auto init=read<float>(argv[2],2ull*n);
  for(float v:init) diag::ensure(std::isfinite(v),"nonfinite start");
  int ndev=0;
  gpu(cudaGetDeviceCount(&ndev));
  int ranks=argc>6 && std::string(argv[6]).rfind("--cards=",0)==0 ?
    std::stoi(std::string(argv[6]).substr(8)) : 1;
  int first=std::string(argv[6]).rfind("--cards=",0)==0 ? 7:6;
  diag::ensure((ranks==1||ranks==2||ranks==4||ranks==8) &&
    ndev>=ranks && first<argc,"card count or missing case");
  std::vector<int> dev;
  std::vector<std::unique_ptr<PairShard>> shards;
  for(int r=0;r<ranks;++r) {
    dev.push_back(r);
    shards.emplace_back(std::make_unique<PairShard>(r,ranks,graph));
  }
  graph.chunks([&](diag::U64 i,const diag::U64* x,diag::U64 len) {
    std::size_t size=0;
    for(auto& sh:shards) size+=sh->push(i,x,len);
    diag::ensure(size==len,"shard coverage");
  });
  gpu(cudaSetDevice(0));
  const auto ab=fastembedr_umap_curve(.1);
  std::cout<<std::fixed<<std::setprecision(6);
  for(int a=first;a<argc;a++) {
    std::string spec=argv[a];
    auto sep=spec.find(':');
    diag::ensure(sep!=std::string::npos,"expected seed:groups");
    int seed=std::stoi(spec),groups=std::stoi(spec.substr(sep+1));
    diag::ensure(seed>=0 && (groups==1||groups==2||groups==4||groups==8),"case");
    auto name="tile"+std::to_string(groups)+"-"+std::to_string(seed);
    auto dst=fs::path(argv[3])/(name+".f32");
    diag::ensure(!fs::exists(dst),"overwrite");
    auto* c=static_cast<MassiveUmapMultiCudaContext*>(
      fastembedr_massive_umap_multigpu_create(n,2,1,200,5,1,ab.first,
        ab.second,1,1,seed,dev.data(),ranks,graph.scale,nullptr,12.*(1ull<<30)));
    if(!c) check(1);
    std::unique_ptr<void,decltype(&fastembedr_massive_umap_multigpu_destroy)>
      owned(c,fastembedr_massive_umap_multigpu_destroy);
    check(fastembedr_massive_umap_multigpu_upload(c,0,n,init.data()));

    gpu(cudaDeviceSynchronize());
    std::cout<<"BEGIN "<<name<<" "<<now()<<std::endl;
    auto t=Tick::now();
    for(int epoch=0;epoch<steps;epoch++) {
      for(int part=0;part<groups;part++){
        check(fastembedr_massive_umap_multigpu_start_epoch(c));
        for(int r=0;r<ranks;r++) {
          auto& sh=*shards[r];
          auto* w=c->workers[r];
          gpu(cudaSetDevice(r));
          pairs_step<<<sh.nblocks,256,0,c->upload_streams[r]>>>(
              w->layout,c->deltas[r],sh.blocks,sh.words,w->params,
              epoch,c->delta_scale,groups,part);
          gpu(cudaGetLastError());
        }
        check(fastembedr_massive_umap_multigpu_finish_epoch(c));
      }
    }
    gpu(cudaDeviceSynchronize());
    double secs=std::chrono::duration<double>(Tick::now()-t).count();
    std::cout<<"END "<<name<<" "<<now()<<std::endl;
    for(int r=0;r<ranks;++r) {
      std::cout<<"RANK "<<name<<" "<<r<<" "<<shards[r]->count;
      for(double t:c->clocks[r].seconds) std::cout<<" "<<t;
      std::cout<<std::endl;
    }
    std::vector<float> y(2ull*n);
    check(fastembedr_massive_umap_multigpu_download(c,0,n,y.data()));
    for(float v:y) diag::ensure(std::isfinite(v),"nonfinite output");
    std::ofstream f(dst,std::ios::binary);
    f.write((char*)y.data(),y.size()*sizeof(float)); f.close();
    diag::ensure(bool(f),"output write");
    std::cout<<"OK "<<name<<" "<<n<<" "<<2*graph.pairs<<" "<<steps<<" "<<secs<<std::endl;
  }
}
}
int main(int argc,char** argv)try {
  bench::pair_run(argc,argv);return 0;
} catch(const std::exception& e) {
  std::cerr<<e.what()<<std::endl;return 1;
}
