"""Bidirectional audit and conversion of the small 1M CSR control."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from quality import require

src=Path(sys.argv[1])
out=Path(sys.argv[2])
n=1_000_000
out.mkdir(exist_ok=False)
ptr=np.fromfile(src/'ptr','<u4').astype(np.int64)
nbr=np.fromfile(src/'ids','<i4')
w=np.fromfile(src/'weights','<f4')
require(ptr.size==n+1 and ptr[0]==0 and np.all(np.diff(ptr)>0)
        and len(nbr)==len(w)==ptr[-1] and nbr.min()>=0 and nbr.max()<n
        and np.min(w)>0 and np.max(w)==1,'invalid CSR')
a=csr_matrix((w,nbr,ptr),shape=(n,n))
require(a.has_canonical_format and not a.diagonal().any()
        and (a!=a.T).nnz==0,'cannot losslessly pair this graph')
ptr.tofile(out/'graph.offsets.u64')
counts=[0]
with (out/'graph.pairs.u64').open('xb') as f:
    for st in range(0,n,65536):
        end=min(st+65536,n)
        i=np.repeat(np.arange(end-st,dtype=np.int32),np.diff(ptr[st:end+1]))
        j=nbr[ptr[st]:ptr[end]]
        z=w[ptr[st]:ptr[end]].view('<u4')
        for high in range(st,n,65536):
            ok=(j>=high)&(j<high+65536)&(i+st<j)
            data=np.empty((ok.sum(),2),'<u4')
            data[:,0]=(i[ok]&65535)|((j[ok]&65535).astype('<u4')<<16)
            data[:,1]=z[ok]
            data.tofile(f)
            counts.append(counts[-1]+len(data))
require(2*counts[-1]==len(w),'edge count mismatch')
np.asarray(counts,dtype='<u8').tofile(out/'graph.tiles.u64')
