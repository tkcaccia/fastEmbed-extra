// Included inside namespace bench by both paired-graph probes.
__global__ void pairs_step(const float* layout,unsigned long long* delta,
    const diag::Block* block,const uint2* edges, EmbedParams p,
    unsigned epoch,double scale,unsigned groups,unsigned part) {
  auto b=block[blockIdx.x];
  unsigned first=b.first+b.count*part/groups;
  unsigned last=b.first+b.count*(part+1)/groups;
  for(unsigned i=first+threadIdx.x;i<last;i+=blockDim.x) {
    const uint2 v=edges[i];
    const float w=__uint_as_float(v.y);
    if(w<p.max_weight/p.n_epochs) continue;
    const int a=b.a+(v.x&65535), dest=b.b+(v.x>>16);
    float period=p.max_weight/fmaxf(w,1.e-6f);
    embed_epoch_delta_edge<2>(layout,delta,a,dest,w,period,p,epoch,scale);
    embed_epoch_delta_edge<2>(layout,delta,dest,a,w,period,p,epoch,scale);
  }
}
