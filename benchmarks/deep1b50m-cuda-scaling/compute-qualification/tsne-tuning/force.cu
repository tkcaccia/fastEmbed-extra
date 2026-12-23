// One physical GPU. Reuse the exact per-shard kernels of the candidate.
// Compare global attraction sums over four sequential row ranges.
#define FAST_BENCH_HELPERS
#include "../blocks/split.cu"
namespace bench {
void force(const fs::path& folder,const fs::path& start) {
  const int n=1000000,k=30;
  const float u=static_cast<float>(0.5/(double(n)*k));
  const auto src=read<int>(folder/"input.ids",n*k);
  const auto distances=read<float>(folder/"input.dist",n*k);
  const auto init=read<float>(start,n*2);
  Device<float> y(init);
  Device<float> material(std::vector<float>(n*2,0.f));
  Device<float> compact(std::vector<float>(n*2,0.f));
  const int offsets[]={0,249999,500000,755555,n};
  std::cout<<"BEGIN force "<<std::fixed<<std::setprecision(6)<<now()<<std::endl;
  for(int r=0;r<4;r++){
    int base=offsets[r],rows=offsets[r+1]-base;
    std::vector<int> ix(rows*k);
    std::vector<float> ds(rows*k);
    for(int i=0;i<rows;i++) for(int j=0;j<k;j++){
      int s=(i+base)*k+j, dst=j*rows+i;
      if(src[s]<0 || src[s]>=n || src[s]==base+i ||
         !std::isfinite(distances[s]) || distances[s]<0)
        throw std::runtime_error("invalid input");
      ix[dst]=src[s];ds[dst]=distances[s];
    }
    Device<int> id(ix),bad(std::vector<int>(1,0));
    Device<float> dist(ds),p(std::vector<float>(rows*k,0));
    opentsne_affinity_sparse_kernel<float><<<(rows+255)/256,256>>>(
      id.data,dist.data,p.data,rows,k,0,float(k),n,base,bad.data);
    gpu(cudaGetLastError());
    int invalid=0;
    gpu(cudaMemcpy(&invalid,bad.data,4,cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(ds.data(),p.data,ds.size()*4,cudaMemcpyDeviceToHost));
    if(invalid || !std::all_of(ds.begin(),ds.end(),[=](float v){return v==u;}))
      throw std::runtime_error("weight mismatch");
    for(int arm=0;arm<2;arm++) {
      opentsne_sparse_attractive_kernel<<<(rows*k+255)/256,256>>>(
        id.data,arm?nullptr:p.data,y.data,arm?compact.data:material.data,
        rows,k,0,n,base,12.f,u);
      gpu(cudaGetLastError());
    }
    gpu(cudaDeviceSynchronize());
  }
  std::vector<float> ref(2*n),alt(2*n);
  gpu(cudaMemcpy(ref.data(),material.data,ref.size()*4,cudaMemcpyDeviceToHost));
  gpu(cudaMemcpy(alt.data(),compact.data,alt.size()*4,cudaMemcpyDeviceToHost));
  double ss=0,err=0,worst=0;
  for(int i=0;i<2*n;i++){
    double d=double(ref[i])-alt[i];
    ss+=double(ref[i])*ref[i];err+=d*d;worst=std::max(worst,std::abs(d));
  }
  std::cout<<"END force "<<now()<<std::endl;
  double relative=std::sqrt(err/ss);
  std::cout<<"rows "<<n<<" uniform weights "<<n*k
           <<" relative_l2 "<<std::scientific<<relative<<" max_abs "<<worst<<std::endl;
  if(!(std::isfinite(ss) && ss>0 && relative<2.e-5))
    throw std::runtime_error("force parity failed");
}
}
int main(int argc,char** argv)try {
  if(argc!=3) throw std::runtime_error("KNN-directory start.f32");
  bench::force(argv[1],argv[2]);return 0;
}catch(const std::exception& e) {
  std::cerr<<e.what()<<std::endl;return 1;
}
