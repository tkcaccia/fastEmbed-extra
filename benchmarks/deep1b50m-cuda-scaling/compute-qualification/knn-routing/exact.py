"""Fixed full-reference controls for the Deep1B routing experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

N, P, K = 1000000, 96, 30
EXPECTED = 'ae1fcd3870e3bd244f6cc4c3d0a0ec5bbedaac76e1ad2bd1d52c2ed73a0442e6'
SEED = 623194

def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()

def load(path):
    with open(path, 'rb') as f:
        nr, p = np.fromfile(f, '<i4', 2)
        assert nr >= N and p == P
        x = np.fromfile(f, '<f4', N*P).reshape(N,P)
    if digest(x) != EXPECTED or not np.isfinite(x).all():
        raise ValueError("Unexpected Deep1B input")
    return x

def exact(x, queries):
    """All distances in double precision. Ties break by original dataset index."""
    d = x.astype(np.float64)
    sq = np.einsum('ij,ij->i',d,d)
    out = np.empty((len(queries),K),np.int32)
    for s in range(0,len(queries),32):
        q=queries[s:s+32]
        z=d[q]@d.T
        z *= -2
        z += sq
        z += sq[q,None]
        z[np.arange(len(q)),q]=np.inf
        for i, row in enumerate(z):
            cutoff=np.partition(row,K-1)[K-1]
            hits=np.flatnonzero(row<=cutoff)
            out[s+i]=hits[np.argsort(row[hits],kind='stable')[:K]]
        del z
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('work',type=Path)
    p.add_argument('--saved',help='Optional matching zero-based row-major rank-30 u32 graph')
    args=p.parse_args()
    args.work.mkdir(exist_ok=False,parents=True)
    x=load(args.input)
    ids=np.random.default_rng(SEED).choice(N,65536+512+1024,replace=False)
    q = ids[:1536]
    start=time.perf_counter()
    gold=exact(x,q)
    result=dict(rows=N,dim=P,k=K,screen=512,heldout=1024,seed=SEED,
        input_sha256=EXPECTED,query_sha256=digest(q.astype('<i8')),
        gold_sha256=digest(gold),elapsed_s=time.perf_counter()-start)
    for i in [0,511,512,1535]:
        z=np.empty(N,np.float64)
        for s in range(0,N,16384):
            delta=x[s:s+16384].astype(np.float64)-x[q[i]]
            z[s:s+len(delta)]=np.einsum('ij,ij->i',delta,delta)
        z[q[i]]=np.inf
        assert np.array_equal(gold[i],z.argsort(kind='stable')[:K])
    if args.saved:
        a=np.memmap(args.saved,mode='r',dtype='<i4',shape=(N,K))
        assert os.stat(args.saved).st_size==4*N*K
        result['saved_sha256']=digest(a)
        score=(gold[:,:,None]==a[q,None,:]).any(axis=2).mean(axis=1)
        result['saved_recall']=[score[:512].mean(),score[512:].mean()]
    np.savez(args.work/'exact.npz',q=q,train=ids[1536:],gold=gold)
    text=json.dumps(result,indent=2)
    (args.work/'exact.json').write_text(text+'\n')
    print(text)

if __name__=='__main__':
    main()
