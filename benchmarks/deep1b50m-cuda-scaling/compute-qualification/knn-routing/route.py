"""CPU routing feasibility. Uses no GPU and makes no timing projection."""
import argparse
import json
from pathlib import Path
import numpy as np
from exact import load,digest,N,P,K

def costs(x,c):
    """Squared L2 cost in bounded blocks."""
    out=np.empty((len(x),len(c)),np.float64)
    for i in range(0,len(x),16384):
        d=x[i:i+16384].astype(np.float64)
        out[i:i+len(d)]=np.einsum('ij,ij->i',d,d)[:,None]+np.einsum('ij,ij->i',c,c)-2*d@c.T
    return out

def balance(z):
    """Fit additive prices on training data only to avoid a hot shard."""
    g=z.shape[1]
    price=np.zeros(g)
    step=np.median(np.ptp(z,axis=1))*.5
    best=np.inf
    for i in range(120):
        counts=np.bincount((z+price).argmin(1),minlength=g)
        err=counts/max(1,len(z))-1/g
        if np.max(np.abs(err))<best:
            keep=price.copy()
            best=np.max(np.abs(err))
        if best<1/len(z): break
        price+=step*err
        if i in (49,89): step*=.2
    return keep

def calibrate(scores, refs, q, gold, target):
    """Find smallest score cutoff attaining screen coverage, with tie inclusion."""
    need=np.where(refs[gold],scores[q,None,:],np.inf).min(axis=2)
    if not np.isfinite(need).all(): raise ValueError('Unassigned row')
    return float(np.quantile(need.ravel(),target,method='higher'))

def summarize(mask,refs,q,gold,saved):
    """Coverage is the fraction of exact neighbors available for reranking."""
    g=refs.shape[1]
    reachable=(mask[q,None,:]&refs[gold]).any(axis=2)
    if saved is not None:
        same=(gold[:,:,None]==saved[q,None,:]).any(axis=2)
        retained=(same&reachable).mean(axis=1)
    nref=refs.sum(0)
    nq=mask.sum(0)
    cover=reachable.mean(axis=1)
    r=dict(screen=float(cover[:512].mean()),heldout=float(cover[512:].mean()),
        heldout_replay=float(retained[512:].mean()) if saved is not None else None,
        heldout_all30=float((cover[512:]==1).mean()),
        mean_partitions=float(mask.sum()/N),reference_factor=float(nref.sum()/N),
        hottest_query_fraction=float(nq.max()/N),largest_index_ratio=float(nref.max()*g/N),
        reference_rows=nref.tolist(),query_rows=nq.tolist())
    # Upper bound: perfect per-index recall, unlimited rerank, no duplicates.
    return r

def study(x,records,saved,work,g):
    data=work/f'{g}-centers.bin'
    c=np.fromfile(data,'<f8').reshape(g,P)
    dist=costs(x,c)
    q,gold,train=records['q'],records['gold'],records['train']
    rows={}
    def run(name,mask,refs,**extra):
        assert mask.shape==refs.shape==(N,g) and mask.any(1).all() and refs.any(1).all()
        rows[name]=dict(**summarize(mask,refs,q,gold,saved), **extra)
    cont=np.arange(g)==(np.arange(N)*g//N)[:,None]
    run("ordinary",np.ones((N,g),dtype=bool),cont)
    cc=x.reshape(g,-1,P).mean(axis=1,dtype=np.float64)
    arbitrary=costs(x,cc)
    run("contiguous-top2",arbitrary<=np.partition(arbitrary,1,axis=1)[:,1,None],cont)
    del arbitrary,cont
    for block,price in [('spatial',np.zeros(g)),('balanced',balance(dist[train]))]:
        z=dist+price
        best=z.min(axis=1)
        order=z.argsort(axis=1,kind='stable')
        rank=np.empty(order.shape,np.uint8)
        np.put_along_axis(rank,order,np.arange(g,dtype=np.uint8)[None,:],axis=1)
        rank0=(rank==0)
        margin=(z-best[:,None])/np.maximum(dist[np.arange(N),order[:,0],None],1e-12)
        run(block+'-top2',rank<2,rank0)
        run(block+'-margin30', (rank<2)|((rank<4)&(margin<=.3)),rank0)
        for overlap in (0,.10,.25,.50,1.0):
            # At most one extra reference copy near the boundary.
            if overlap:
                threshold=np.quantile(margin[train,order[train,1]],overlap)
                refs=rank0|((rank==1)&(margin<=threshold))
            else:
                threshold=0
                refs=rank0
            for target in (.995,.999):
                cutoff=calibrate(margin,refs,q[:512],gold[:512],target)
                run(f'{block}-copy{overlap:g}-target{target}',margin<=cutoff,refs,
                    margin=cutoff,copy_margin=float(threshold),target=target)
        # Compute a strict, offline ceiling on the quality of *any* fixed
        # two-shard selector by allowing it to see the exact neighbor IDs.
        counts=rank0[gold].sum(axis=1)
        ideal=np.sort(counts,axis=1)[:,-2:].sum(axis=1)/K
        rows[block+'-top2']['oracle_recall_ceiling']=float(ideal[512:].mean())
    return dict(centers_sha256=digest(c),arms=rows)

def main():
    args=argparse.ArgumentParser()
    args.add_argument('input')
    args.add_argument('work',type=Path)
    args.add_argument('--saved')
    args.add_argument('--result',type=Path,required=True)
    a=args.parse_args()
    x=load(a.input)
    records=np.load(a.work/'exact.npz')
    exact=json.loads((a.work/'exact.json').read_text())
    assert digest(records['gold'])==exact['gold_sha256']
    assert digest(records['q'].astype('<i8'))==exact['query_sha256']
    saved=None
    if a.saved:
        saved=np.memmap(a.saved,dtype='<i4',mode='r',shape=(N,K))
        assert digest(saved)==exact['saved_sha256']
    result=dict(scope='routing-only CPU replay; no partition ANN, no GPU times',
        exact=exact,shards={})
    for g in (4,8):
        out=study(x,records,saved,a.work,g)
        result['shards'][g]=out
        print('gpus',g)
        for k,r in out['arms'].items():
            print(k,*(round(r[f],4) for f in ('heldout','mean_partitions',
                'largest_index_ratio','hottest_query_fraction')),
                round(r.get('oracle_recall_ceiling',0),5),flush=True)
    with a.result.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
if __name__=='__main__': main()
