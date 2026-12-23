#include "nn_cagra_adaptive.hpp"
#include <fstream>
#include <string>
#include <iostream>
using std::string;
void require(bool ok) { if (!ok) throw std::runtime_error("routing audit failed"); }
template<class T> std::vector<T> read(const string& name, int n) {
  std::vector<T> a(n);
  std::ifstream f(name, std::ios::binary);
  require(bool(f.read((char*)a.data(),n*sizeof(T))) && f.peek()==EOF);
  return a;
}
template<class T> void put(const string& path,const std::vector<T>& a) {
  std::ofstream f(path,std::ios::binary);
  f.write((const char*)a.data(),a.size()*sizeof(T)); f.close();
  require(bool(f));
}
int main(int argc,char** argv) {
  require(argc==4);
  string root=string(argv[2])+"/", out=string(argv[3])+"/";
  constexpr int n=1000000,p=96,g=4;
  auto q=read<int>(root+"q.i32",1536);
  auto c=read<double>(root+"4-centers.bin",g*p);
  auto prices=read<double>(root+"4-policy.bin",g+1);
  auto counts=read<int>(root+"4-counts.i32",g*2);
  double cut=prices.back(); prices.pop_back();
  faissr::CagraRouting router(n,p,g,cut,c,prices);
  std::vector<float> x(n*p), buf;
  std::ifstream f(argv[1],std::ios::binary);
  int hdr[2]; require(bool(f.read((char*)hdr,8)) && hdr[0]>=n && hdr[1]==p);
  require(bool(f.read((char*)x.data(),n*p*sizeof(float))));
  router.plan([&](int first,int rows,float* target) {
    std::copy_n(x.data()+first*p,rows*p,target);
  },4096,129);
  put(out+"masks",router.masks);
  for (int row:q) {
    require(row>=0 && row<n);
    buf.insert(buf.end(),x.data()+p*row,x.data()+p*(row+1));
  }
  put(out+"queries",buf);
  for(int j=0;j<g;j++) {
    const string stem=out+std::to_string(j);
    int visits=0;
    for(auto m:router.masks) visits+=(m>>j)&1;
    require(router.sizes[j]==counts[j] && std::abs(visits-counts[g+j])<=1);
    std::vector<int> ids(router.mapping.begin()+router.start[j],
        router.mapping.begin()+router.start[j]+router.sizes[j]);
    put(stem+".map",ids);
    buf.clear();buf.reserve(ids.size()*p);
    for(int id:ids) buf.insert(buf.end(),x.data()+id*p,x.data()+(id+1)*p);
    put(stem+".ref",buf);
    buf.clear();
    for(int row:q) if((router.masks[row]>>j)&1)
      buf.insert(buf.end(),x.data()+p*row,x.data()+p*(row+1));
    put(stem+".query",buf);
    std::cout<<j<<" rows="<<ids.size()<<" visits="<<visits
       <<" probe="<<buf.size()/p<<std::endl;
  }
}
