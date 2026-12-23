"""Frozen 1M policy transfer. Exact self-KNN on new Deep1B 10M/50M queries."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
            'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var] = '3'
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
import numpy as np

from exact import EXPECTED, digest, P, K

N10, N50 = 10_000_000, 50_000_000
HASH = {1_000_000:EXPECTED,
    N10:'0cff70a2670d2b14108d9f3195a21e75f7964128d2e2cdba5127ba568e6c7334',
    N50:'31f974fbc76702e06cd07fb639f313440313745ff2870d20c54d6d0a13c61890'}
POLICY = {4:'a8ad5fad88020c64437ac8990df03030f9a33a14a1cd34653f0577a819f3a46e',
          8:'6aac1bdbab57ff3dac8b276b0ea1743e2edaf5dafa3830cc63f2a82141fd8c9f'}
OLD = '9e8877f168375d921d0e35dd931a4d397019c134958933c0e93f927d32fe3c83'
SEED = 1947302
HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parents[1]/'resident-paired-20261211/runner-source/shared/exact-50m.csv'

def verify(ok, message):
    if not ok:
        raise ValueError(message)

def panels(work):
    verify(hashlib.sha256(FIXTURE.read_bytes()).hexdigest()==OLD, 'historical panel hash')
    records = np.loadtxt(FIXTURE, delimiter=',',skiprows=1,dtype='<i4').reshape(128,K,3)
    oldq = records[:,0,0]-1
    gold = records[:,:,2]-1
    verify((records[:,:,0]==oldq[:,None]+1).all() and np.unique(oldq).size==128
           and (records[:,:,1]==np.arange(1,K+1)).all(), 'query IDs or rank order')
    verify((oldq>=0).all() and (oldq<N50).all() and (gold>=0).all() and
           (gold<N50).all() and (gold!=oldq[:,None]).all() and
           (np.diff(np.sort(gold,axis=1),axis=1)>0).all(), 'historical reference IDs')
    initial = np.load(work/'exact.npz')
    skip = set(initial['train']) | set(initial['q'])
    verify(not skip.intersection(oldq),'query overlap')
    skip.update(oldq)
    rng = np.random.default_rng(SEED)
    def draw(size,n):
        ids=[]
        while len(ids)<n:
            i = int(rng.integers(size))
            if i not in skip:
                ids.append(i)
                skip.add(i)
        return np.asarray(ids,dtype='<i4')
    return draw(N10,512),draw(N50,256),oldq,gold

def distances(x, q, norm):
    z = q @ x.T
    z *= -2
    z += norm
    z += np.einsum('ij,ij->i',q,q)[:,None]
    return z

def read_rows(f, ids):
    rows=[]
    for i in ids:
        f.seek(8+int(i)*P*4)
        rows.append(np.fromfile(f,'<f4',P))
    return np.array(rows,dtype='<f8')

class Search:
    def __init__(self, ids, f):
        self.q = ids
        self.qx = read_rows(f,ids)
        self.ids = np.full((len(ids),K),-1,np.int32)
        self.d = np.full((len(ids),K),np.inf)
    def update(self, x, norm, first):
        z = distances(x,self.qx,norm)
        within = np.flatnonzero((self.q>=first)&(self.q<first+len(x)))
        z[within,self.q[within]-first] = np.inf
        for i,row in enumerate(z):
            # Keep every tie at the current boundary, then compare original IDs.
            hit = np.flatnonzero(row<=self.d[i,-1])
            if not len(hit):
                continue
            if len(hit)>K*4:
                threshold = np.partition(row[hit],K-1)[K-1]
                hit = hit[row[hit]<=threshold]
            vals = np.concatenate([self.d[i],row[hit]])
            ids = np.concatenate([self.ids[i],hit+first])
            idx = np.lexsort((ids,vals))[:K]
            self.ids[i],self.d[i] = ids[idx],vals[idx]
    def check(self,f):
        verify((self.ids>=0).all() and (self.q[:,None]!=self.ids).all() and
               (np.diff(np.sort(self.ids,axis=1),axis=1)>0).all(), 'invalid neighbors')
        for i in [0,len(self.q)-1]:
            delta = read_rows(f,self.ids[i])-self.qx[i]
            np.testing.assert_allclose(np.einsum('ij,ij->i',delta,delta),
                                       self.d[i],rtol=1e-11,atol=1e-13)

class Router:
    def __init__(self, g, work, two=None):
        self.g = g
        self.c = np.fromfile(work/f'{g}-centers.bin','<f8').reshape(g,P)
        if two:
            from two import CENTERS, POLICIES
            policy = np.fromfile(work/two/'2-policy.bin','<f8')
            verify(g == 2 and digest(self.c) == CENTERS and
                   digest(policy) == POLICIES[two], 'two-way policy changed')
            self.b = policy[:2]
            self.cut = policy[2:,None]
        else:
            self.original_policy(work, g)
        self.owner = np.empty(N50,dtype=np.uint8)
        self.mask = np.empty(N50,dtype=np.uint8)
        self.loads = np.zeros(g,np.int64)
        self.sizes = np.zeros(g,np.int64)

    def original_policy(self, work, g):
        policy = np.fromfile(work/f'{g}-policy.bin','<f8')
        pilot = json.loads((HERE/'routes.json').read_text())['shards'][str(g)]
        verify(digest(self.c)==pilot['centers_sha256'] and digest(policy)==POLICY[g],
               '1M policy changed')
        self.b,self.cut = policy[:-1],policy[-1]
        verify(self.cut==pilot['arms']['balanced-copy0-target0.999']['margin'],'margin changed')
    def update(self,x,norm,first):
        z = distances(x,self.c,norm)
        z += self.b[:,None]
        best = z.argmin(0)
        low = z[best,np.arange(len(x))]
        tau = self.cut*np.maximum(1.e-12,low-self.b[best])
        visit = (z-low)<=tau
        sl = slice(first,first+len(x))
        self.owner[sl] = best
        self.mask[sl] = np.packbits(visit,axis=0,bitorder='little')[0]
        self.loads += visit.sum(1)
        self.sizes += np.bincount(best,minlength=self.g)
    def evaluate(self,n,q,gold):
        verify(self.sizes.sum()==n and (self.loads>=self.sizes).all(),'routing counts')
        owners = self.owner[gold]
        ok = ((self.mask[q,None] >> owners) & 1).astype(bool)
        best = np.sort((owners[:,:,None]==np.arange(self.g)).sum(1),axis=1)
        return dict(queries=len(q), hits=int(ok.sum()), possible=int(ok.size),
                    coverage=float(ok.mean()), queries_with_all30=int(ok.all(1).sum()),
                    query_se=float(ok.mean(1).std(ddof=1)/np.sqrt(len(q))),
                    oracle_two_coverage=float(best[:,-2:].sum()/ok.size),
                    visits_per_query=float(self.loads.sum()/n),
                    visit_reduction=float(1-self.loads.sum()/(n*self.g)),
                    largest_reference_ratio=float(self.sizes.max()*self.g/n),
                    largest_query_fraction=float(self.loads.max()/n),
                    reference_rows=self.sizes.tolist(),query_rows=self.loads.tolist())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('input',type=Path)
    ap.add_argument('work',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--two',choices=('shared','balanced'))
    a=ap.parse_args()
    policies = POLICY
    if a.two:
        from two import POLICIES
        policies = {2:POLICIES[a.two]}
    verify(not a.output.exists(),'use a new output path')
    verify(a.input.stat().st_size==8+4*P*N50,'wrong fbin length')
    q10,q50,qold,old=panels(a.work)
    start=time.perf_counter()
    result=dict(scope='CPU routing coverage only, no per-partition ANN or GPU',
                seed=SEED,policy_sha256=policies,reference_sha256=OLD,panels={})
    guids = {N10:q10,N50:q50}
    with open(a.input,'rb') as f:
        verify(tuple(np.fromfile(f,'<i4',2))==(N50,P),'shape')
        ten = Search(q10,f)
        fifty = Search(np.concatenate([q50,qold[:8]]),f)
        routes = [Router(g,a.work,a.two) for g in policies]
        f.seek(8)
        h=hashlib.sha256()
        first=0
        for milestone in range(1_000_000,N50+1,1_000_000):
            while first<milestone:
                count=min(32768,milestone-first)
                raw=np.fromfile(f,'<f4',count*P).reshape(count,P)
                verify(np.isfinite(raw).all(),'non-finite input')
                h.update(memoryview(raw).cast('B'))
                x=raw.astype(np.float64)
                norm=np.einsum('ij,ij->i',x,x)
                for r in routes: r.update(x,norm,first)
                if first<N10: ten.update(x,norm,first)
                fifty.update(x,norm,first)
                first+=count
            if first in HASH: verify(h.hexdigest()==HASH[first],'prefix changed')
            if first in guids:
                q=guids[first]
                ref=(ten if first==N10 else fifty).ids[:len(q)]
                result['panels'][first]=dict(sha256=h.hexdigest(),query_sha256=digest(q),
                   exact_ids_sha256=digest(ref),shards={r.g:r.evaluate(first,q,ref) for r in routes})
                print(result['panels'][first],flush=True)
            if first%5_000_000==0 or first==1_000_000:
                print(first,'rows',round(time.perf_counter()-start,1),'s',
                      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'KiB',flush=True)
        ten.check(f)
        fifty.check(f)
        overlap=(fifty.ids[-8:,:,None]==old[:8,None,:]).any(axis=2).sum()
        verify(overlap==8*K,'historical panel audit differs')
        result['historical_50m'] = dict(rechecked_queries=8,
             exact_hits=int(overlap), shards={r.g:r.evaluate(N50,qold,old) for r in routes})
    result['seconds']=round(time.perf_counter()-start,3)
    result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['threads']=len(os.listdir('/proc/self/task'))
    verify(result['threads']<=3 and result['peak_rss_kib']<3*1024**2,'resource limit')
    with a.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')

if __name__=='__main__': main()
