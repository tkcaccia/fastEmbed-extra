// The directory is shared. Each device gets a disjoint contiguous interval
// of records. Cut only between blocks, so the split inside a block and the
// random keys for its two directed edges stay identical across card counts.
struct PairShard {
  int rank;
  std::size_t begin, count;
  unsigned nblocks;
  diag::Block* blocks=nullptr;
  uint2* words=nullptr;
  PairShard(int r,int ranks,const diag::Graph& g) : rank(r) {
    const auto split=[&](int i) {
      return std::lower_bound(g.blocks.begin(),g.blocks.end(),
        g.pairs*i/ranks,[](const diag::Block& a,diag::U64 x){
          return a.first<x;
        });
    };
    auto lo=split(r), hi=split(r+1);
    diag::ensure(lo!=hi,"empty device partition");
    std::vector<diag::Block> b(lo,hi);
    begin=b.front().first;
    count=std::size_t(b.back().first)+b.back().count-begin;
    nblocks=static_cast<unsigned>(b.size());
    for(auto& x:b) x.first-=unsigned(begin);
    gpu(cudaSetDevice(rank));
    size_t avail,total;
    gpu(cudaMemGetInfo(&avail,&total));
    auto padded=(std::size_t(g.n)+ranks-1)/ranks*ranks;
    auto bytes=8*count+b.size()*sizeof(diag::Block)+24*padded;
    diag::ensure(bytes+(512ull<<20)<=std::min<uint64_t>(avail,12ull<<30),
                 "need more device memory");
    try {
      gpu(cudaMalloc(&words,8*count));
      gpu(cudaMalloc(&blocks,b.size()*sizeof(diag::Block)));
      gpu(cudaMemcpy(blocks,b.data(),b.size()*sizeof(diag::Block),
                     cudaMemcpyHostToDevice));
    } catch(...) {
      if(blocks) cudaFree(blocks);
      if(words) cudaFree(words);
      throw;
    }
  }
  PairShard(const PairShard&)=delete;
  PairShard& operator=(const PairShard&)=delete;
  ~PairShard() {
    cudaSetDevice(rank);
    cudaFree(blocks);
    cudaFree(words);
  }
  std::size_t push(std::size_t pos,const diag::U64* x,std::size_t len) {
    auto a=std::max(pos,begin), b=std::min(pos+len,begin+count);
    if(b<=a) return 0;
    gpu(cudaSetDevice(rank));
    gpu(cudaMemcpy(words+(a-begin),x+(a-pos),8*(b-a),cudaMemcpyHostToDevice));
    return b-a;
  }
};
