"""Transfer a screened routing policy to native replay and future GPU trials."""
from route import balance, costs, load, digest, N, P
import numpy as np
from pathlib import Path
import json
import sys
x=load(sys.argv[1])
work=Path(sys.argv[2])
results=json.loads(Path(sys.argv[3]).read_text())
records=np.load(work/'exact.npz')
assert digest(records['gold'])==results['exact']['gold_sha256']
assert digest(records['q'].astype('<i8'))==results['exact']['query_sha256']
for name in ('q','gold'):
    records[name].astype('<i4').tofile(work/(name+'.i32'))
for g in (4,8):
    c=np.fromfile(work/f'{g}-centers.bin','<f8').reshape(g,P)
    row=results['shards'][str(g)]
    assert digest(c)==row['centers_sha256']
    b=balance(costs(x[records['train']],c))
    score=row['arms']['balanced-copy0-target0.999']
    np.concatenate((b,[score['margin']])).astype('<f8').tofile(work/f'{g}-policy.bin')
    np.asarray(score['reference_rows']+score['query_rows'],dtype='<i4').tofile(work/f'{g}-counts.i32')
