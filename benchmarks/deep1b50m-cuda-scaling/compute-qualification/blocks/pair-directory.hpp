#pragma once
// Standalone reader for the native paired, symmetric UMAP graph. This is
// a research control, restricted to the little-endian, 32-bit ID format.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>
#include <algorithm>
#include <iostream>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace diag {
using U64=std::uint64_t;
struct Block { unsigned first, count, a, b; };
inline void ensure(bool ok,const char* what) {if(!ok) throw std::runtime_error(what);}
template<class T> std::vector<T> load(const std::filesystem::path& path,
                                      std::size_t n) {
  ensure(std::filesystem::file_size(path)==n*sizeof(T),"file size");
  std::vector<T> x(n);
  ensure(bool(std::ifstream(path,std::ios::binary).read((char*)x.data(),n*sizeof(T))),"read");
  return x;
}
struct Graph {
  const std::filesystem::path root;
  const unsigned n;
  std::vector<Block> blocks;
  U64 pairs=0;
  double scale=0;
  Graph(const std::filesystem::path& dir,unsigned rows):root(dir),n(rows) {
    ensure(n>=2 && n<=50000000u,"qualification scope");
    unsigned tiles=(n+65535u)/65536u;
    auto cells=load<U64>(root/"graph.tiles.u64",tiles*(tiles+1)/2+1);
    pairs=cells.back();
    ensure(pairs && pairs<=30ull*n && !cells[0] &&
      std::is_sorted(cells.begin(),cells.end()) &&
      std::filesystem::file_size(root/"graph.pairs.u64")==pairs*8,"directory");
    unsigned cell=0;
    for(unsigned a=0;a<tiles;a++) for(unsigned b=a;b<tiles;b++,cell++){
      for(auto j=cells[cell];j<cells[cell+1];j+=4096)
        blocks.push_back({unsigned(j),unsigned(std::min<U64>(4096,
          cells[cell+1]-j)),a*65536u,b*65536u});
    }
    // Identical precision budget to the production bridge at 200 epochs,
    // five negatives and learning rate one, even for a prefix test.
    double limit=(std::ldexp(1.,62)/(2.*pairs*1001.)-0.5)/4.;
    ensure(limit>=256.,"precision");
    scale=std::exp2(std::floor(std::log2(std::min(limit,std::ldexp(1.,24)))));
  }
  template<typename F> void chunks(F f) const {
    std::ifstream in(root/"graph.pairs.u64",std::ios::binary);
    std::vector<U64> buf(std::min<U64>(pairs,1u<<22));
    for(U64 i=0;i<pairs;i+=buf.size()){
      U64 len=std::min<U64>(buf.size(),pairs-i);
      ensure(bool(in.read((char*)buf.data(),len*8)),"truncated");
      f(i,buf.data(),len);
    }
  }
  void audit() const {
    auto expected=load<U64>(root/"graph.offsets.u64",n+1);
    ensure(!expected.front() && std::is_sorted(expected.begin(),expected.end())
           && expected.back()==2*pairs,"row pointers");
    std::vector<unsigned> degree(n);
    std::size_t tile=0;
    U64 unit=0,active=0;
    chunks([&](U64 pos,U64* buf,U64 len) {
      for(U64 j=0;j<len;j++){
        if (pos+j>=blocks[tile].first+blocks[tile].count) ++tile;
        auto t=blocks.at(tile);
        auto w=buf[j];
        unsigned a=t.a+(w&65535),b=t.b+((w>>16)&65535);
        float weight; unsigned bits=w>>32; std::memcpy(&weight,&bits,4);
        ensure(a<b && b<n && weight>0 && weight<=1,"edge data");
        ++degree[a];++degree[b];unit+=weight==1.f;active+=weight>=1.f/200;
      }
    });
    for(unsigned i=0;i<n;i++) ensure(degree[i]==expected[i+1]-expected[i],"degree");
    ensure(unit>0,"normalization");
    std::cout<<"rows "<<n<<" pairs "<<pairs<<" eligible "<<active
             <<" unit "<<unit<<" blocks "<<blocks.size()<<" scale "<<U64(scale)<<std::endl;
  }
};
}
