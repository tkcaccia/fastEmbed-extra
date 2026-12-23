#include "nn_cagra_adaptive.hpp"
#include <fstream>
#include <iostream>
#include <string>
#include <numeric>

void check(bool pass) {
  if (!pass) throw std::runtime_error("CAGRA replay check failed");
}

template<class T>
std::vector<T> read(const std::string& path, int n) {
  std::ifstream file(path, std::ios::binary);
  std::vector<T> out(n);
  check(bool(file.read(reinterpret_cast<char*>(out.data()), out.size()*sizeof(T))));
  check(file.peek()==EOF);
  return out;
}

void synthetic(int g, double margin) {
  const int n=137, p=2, k=3, width=k+1;
  std::vector<float> x(n*p);
  std::vector<double> centers(g*p);
  for (int j=0; j<g; ++j) centers[j*p]=j*10;
  for (int i=0; i<n; ++i) {
    x[i*p]=10*(i%g);
    x[i*p+1]=(i/3)%7; // ties and zero distances
  }
  faissr::CagraRouting router(n,p,g,margin,centers,std::vector<double>(g));
  auto copy=[&](int first,int count,float* out) {
    std::copy_n(x.data()+first*p,count*p,out);
  };
  router.plan(copy,11,width+1);
  std::vector<int> work(g);
  for (int first=0; first<n; first+=9) {
    const int count=std::min(n-first,9);
    std::vector<faissr::CagraBatch> batches;
    auto distance=[&](const float* a, int id) {
      float d=0;
      for(int j=0; j<p; ++j) d+=std::pow(a[j]-x[id*p+j],2);
      return d;
    };
    for (int j=0; j<g; ++j) {
      auto search=[&](const float* q,int rows) {
        faissr::CagraBatch b;
        for(int r=0; r<rows; ++r) {
          std::vector<std::pair<float,int>> ranked;
          for(int i=0; i<router.sizes[j]; ++i)
            ranked.emplace_back(distance(q+r*p,router.mapping[router.start[j]+i]),i);
          std::sort(ranked.begin(),ranked.end());
          for(int i=0; i<width; ++i) {
            b.ids.push_back(ranked[i].second);
            b.distances.push_back(ranked[i].first);
          }
        }
        return b;
      };
      batches.push_back(router.query(j,first,count,x.data()+p*first,width,search,work[j]));
    }
    int wrote=0;
    faissr::merge_cagra_candidates(batches,std::vector<faissr::CagraShard>(g,{0,n}),
      first,count,k,n,first,[&](std::size_t slot,int id,float d) {
        const int q=slot%n, rank=slot/n;
        std::vector<std::pair<float,int>> expected;
        for (int i=0; i<n; ++i)
          if (i!=q && (router.masks[q]&(1u<<(i%g))))
            expected.emplace_back(distance(x.data()+p*q,i),i+1);
        std::sort(expected.begin(),expected.end());
        check(q>=first && q<first+count && rank<k && expected[rank]==std::make_pair(d,id));
        ++wrote;
      });
    check(wrote==count*k);
  }
  int miss=0;
  try {
    router.query(0,0,1,x.data(),width,[&](const float*,int) {
      return faissr::CagraBatch{std::vector<std::int64_t>(width,n),std::vector<float>(width)};
    },miss);
    check(false);
  } catch(const std::runtime_error& e) {check(std::string(e.what()).find("local ID")!=std::string::npos);}
  bool called=false;
  if (margin==0)
    router.query(0,1,1,x.data()+p,width,[&](const float*,int) {
      called=true; return faissr::CagraBatch{};
    },miss);
  check(!called);
  std::cout<<"fixture cards="<<g<<" margin="<<margin<<" passed\n";
}

int main(int argc, char** argv) {
  check(argc==3);
  for (int g : {2,4,8}) for (auto m : {0.,1.e20}) synthetic(g,m);
  const int n=1000000, p=96, k=30;
  std::string root=std::string(argv[2])+"/";
  auto q=read<int>(root+"q.i32",1536), gold=read<int>(root+"gold.i32",1536*k);
  for (int g : {4,8}) {
    std::string prefix=root+std::to_string(g)+"-";
    auto centers=read<double>(prefix+"centers.bin",g*p);
    auto prices=read<double>(prefix+"policy.bin",g+1);
    auto counts=read<int>(prefix+"counts.i32",2*g);
    double cut=prices.back(); prices.pop_back();
    faissr::CagraRouting router(n,p,g,cut,centers,prices);
    std::ifstream input(argv[1],std::ios::binary);
    input.seekg(8);
    router.plan([&](int,int count,float* out){
       check(bool(input.read(reinterpret_cast<char*>(out),count*p*sizeof(float))));
    },4096,129);
    std::vector<int> owner(n,-1);
    for(int j=0; j<g; ++j) {
      check(router.sizes[j]==counts[j]);
      int queries=0;
      for(auto m : router.masks) queries+=(m>>j)&1;
      check(std::abs(queries-counts[g+j])<=1); // final bit of the calibration tie
      for(int r=0; r<router.sizes[j]; ++r) {
        auto id=router.mapping[router.start[j]+r];
        check(owner[id]==-1 && (router.masks[id]&(1u<<j)));
        owner[id]=j;
      }
    }
    int hits=0;
    for(int i=512; i<1536; ++i)
      for(int j=0; j<k; ++j)
        hits+=(router.masks[q[i]]>>owner[gold[i*k+j]])&1;
    std::cout<<"cards="<<g<<" heldout="<<hits<<"/"<<1024*k<<" coverage="<<hits/(1024.*k)<<'\n';
    check(hits>.99*1024*k);
  }
}
