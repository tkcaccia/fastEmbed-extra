// Research harness. Compile against the exact source of the installed package.
// Use the production edge, RNG, communication, fixed-point and update kernels.
#include "embedding_cuda_kernels.cpp"
#include "umap_optimizer_common.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <filesystem>
namespace fs = std::filesystem;
namespace bench {
using Tick = std::chrono::steady_clock;
void gpu(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(int e) {
  if (e) throw std::runtime_error(fastembedr_cuda_embedding_last_error());
}
double now() {
  return std::chrono::duration<double>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}
template<class T> std::vector<T> read(fs::path f, std::size_t count) {
  if (fs::file_size(f) != count*sizeof(T)) throw std::runtime_error(f);
  std::vector<T> x(count);
  if (!std::ifstream(f,std::ios::binary).read((char*)x.data(),count*sizeof(T)))
    throw std::runtime_error("short read");
  return x;
}
template<class T> struct Device {
  T* data = nullptr;
  explicit Device(const std::vector<T>& host) {
    gpu(cudaMalloc(&data,host.size()*sizeof(T)));
    gpu(cudaMemcpy(data,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice));
  }
  ~Device(){cudaFree(data);}
};
#ifndef FAST_BENCH_HELPERS
__global__ void segmented(const float* layout, unsigned long long* delta,
    int n, const unsigned* ptr, const int* target, const float* weight,
    EmbedParams p, unsigned epoch, double scale, unsigned parts, unsigned part,
    bool byEdge) {
  const auto tile = byEdge ? blockIdx.x : blockIdx.x*parts+part;
  const auto row = tile * (blockDim.x/32) + threadIdx.x/32;
  if (row >= n) return;
  const auto end = ptr[row+1];
  const auto begin = ptr[row];
  const auto from = byEdge ? begin + (end-begin)*uint64_t(part)/parts : begin;
  const auto to = byEdge ? begin + (end-begin)*uint64_t(part+1)/parts : end;
  for (auto j=from+threadIdx.x%32; j<to; j+=32) {
    const float w = weight[j];
    if (w < p.max_weight/p.n_epochs) continue;
    embed_epoch_delta_edge<2>(layout,delta,row,target[j],w,
        p.max_weight/fmaxf(w,1.e-6f),p,epoch,scale);
  }
}
void run(int argc, char** argv) {
  if (argc < 7) throw std::runtime_error("graph start out n epochs seed:groups...");
  fs::path graph(argv[1]), out(argv[3]);
  int n=std::stoi(argv[4]), epochs=std::stoi(argv[5]);
  if (n<2 || n>1000000 || epochs<2) throw std::runtime_error("size");
  auto ptr=read<unsigned>(graph/"ptr",n+1);
  if (ptr[0] || !std::is_sorted(ptr.begin(),ptr.end())) throw std::runtime_error("ptr");
  const auto edges=ptr.back();
  if(!edges || edges>60000000) throw std::runtime_error("CSR size");
  auto ids=read<int>(graph/"ids",edges);
  auto weights=read<float>(graph/"weights",edges);
  auto init=read<float>(argv[2],2ull*n);
  if (*std::max_element(weights.begin(),weights.end())!=1) throw std::runtime_error("max");
  for (size_t i=0; i<edges; ++i)
    if(ids[i]<0 || ids[i]>=n || !(weights[i]>0 && weights[i]<=1))
      throw std::runtime_error("invalid graph");
  if(!std::all_of(init.begin(),init.end(),[](float v){return std::isfinite(v);}))
    throw std::runtime_error("invalid start");
  size_t avail,total; gpu(cudaMemGetInfo(&avail,&total));
  if (uint64_t(edges)*8 + uint64_t(n)*28 + (512ull<<20) > avail)
    throw std::runtime_error("insufficient space");
  Device<unsigned> dptr(ptr);
  Device<int> did(ids);
  Device<float> dw(weights);
  ptr={};ids={};weights={}; ptr.shrink_to_fit();ids.shrink_to_fit();weights.shrink_to_fit();
  const auto ab=fastembedr_umap_curve(.1);
  std::cout<<std::fixed<<std::setprecision(6);
  for(int a=6;a<argc;++a) {
    std::string arg(argv[a]);
    int seed=std::stoi(arg), groups=std::stoi(arg.substr(arg.find(':')+1));
    bool byEdge=groups<0;
    if (groups == 0 || groups < -8 || groups > 8 || seed<0) throw std::runtime_error("groups");
    groups=std::abs(groups);
    auto name=std::string(byEdge?"edge":"row")+std::to_string(groups)+"-"+std::to_string(seed);
    fs::path dst=out/(name+".f32");
    if(fs::exists(dst)) throw std::runtime_error("refusing overwrite");
    int dev=0;
    auto* ctx=static_cast<MassiveUmapMultiCudaContext*>(
      fastembedr_massive_umap_multigpu_create(n,2,1,epochs,5,1,ab.first,
        ab.second,1,1,seed,&dev,1,16777216.,nullptr,12.*(1ull<<30)));
    if(!ctx) check(1);
    std::unique_ptr<void,decltype(&fastembedr_massive_umap_multigpu_destroy)>
      owned(ctx,fastembedr_massive_umap_multigpu_destroy);
    check(fastembedr_massive_umap_multigpu_upload(ctx,0,n,init.data()));
    auto* w=ctx->workers[0];
    gpu(cudaDeviceSynchronize());
    auto start=Tick::now();
    std::cout<<"BEGIN "<<name<<" "<<now()<<std::endl;
    const int tiles=(n+7)/8;
    const int blocks=byEdge ? tiles : (tiles+groups-1)/groups;
    for(int epoch=0;epoch<epochs;epoch++){
      for(int part=0;part<groups;part++){
        check(fastembedr_massive_umap_multigpu_start_epoch(ctx));
        segmented<<<blocks,256,0,ctx->upload_streams[0]>>>(
          w->layout,ctx->deltas[0],n,dptr.data,did.data,dw.data,w->params,
          epoch,ctx->delta_scale,groups,part,byEdge);
        gpu(cudaGetLastError());
        check(fastembedr_massive_umap_multigpu_finish_epoch(ctx));
      }
    }
    gpu(cudaDeviceSynchronize());
    auto secs=std::chrono::duration<double>(Tick::now()-start).count();
    std::cout<<"END "<<name<<" "<<now()<<std::endl;
    std::vector<float> y(2ull*n);
    check(fastembedr_massive_umap_multigpu_download(ctx,0,n,y.data()));
    if(!std::all_of(y.begin(),y.end(),[](float v){return std::isfinite(v);}))
      throw std::runtime_error("nonfinite coordinates");
    std::ofstream f(dst,std::ios::binary);
    f.write((char*)y.data(),y.size()*sizeof(float)); f.close();
    if(!f) throw std::runtime_error("write failed");
    std::cout<<"OK "<<name<<" "<<n<<" "<<edges<<" "<<epochs<<" "<<secs<<std::endl;
  }
}
}
int main(int argc, char** argv)try {
  bench::run(argc,argv);return 0;
} catch(const std::exception& e) {
  std::cerr<<e.what()<<std::endl;return 1;
}
#else
}
#endif
