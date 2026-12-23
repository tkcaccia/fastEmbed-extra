"""Check the streaming selector against a direct distance and ownership oracle."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from scale import Search, P, K, Router, verify

def main():
    work = Path(sys.argv[1])
    # Force duplicate rows, ties across block boundaries and a short final block.
    x = np.random.default_rng(20261223).integers(-1,2,size=(1081,P)).astype('<f4')
    x[::9] = x[0]
    q = np.array([0, 1, 17, 32, 83, 84, 85, 1080],dtype=np.int32)
    with TemporaryDirectory() as tmp:
        p = Path(tmp)/'toy.fbin'
        with p.open('wb') as f:
            np.array(x.shape,dtype='<i4').tofile(f)
            x.tofile(f)
        with p.open('rb') as f:
            reader=Search(q,f)
            for first in range(0,len(x),84):
                block=x[first:first+84].astype(np.float64)
                reader.update(block,(block**2).sum(1),first)
            reader.check(f)
            sq=((x[q,None,:].astype(np.float64)-x[None,:,:])**2).sum(2)
            sq[np.arange(len(q)),q]=np.inf
            exp=np.argsort(sq,axis=1,kind='stable')[:,:K]
            np.testing.assert_array_equal(exp,reader.ids)
    for g in (4,8):
        rule=Router(g,work)
        block=x.astype(np.float64)
        rule.update(block,(block**2).sum(1),0)
        for i,row in enumerate(block):
            dist=((rule.c-row)**2).sum(1)
            scores=dist+rule.b
            winner=np.argmin(scores)
            verify(rule.owner[i]==winner,'owner differs')
            due=(scores-scores[winner])/max(1e-12,dist[winner])<=rule.cut
            mask=sum(1<<int(j) for j in np.flatnonzero(due))
            verify(rule.mask[i]==mask,'query mask differs')
    print('Streaming self-exclusion, ties, uneven tails and partition masks passed.')

if __name__=='__main__': main()
