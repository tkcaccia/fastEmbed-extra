"""Export distinct training indices and verify that no query is used."""
import numpy as np
import sys
from pathlib import Path
from exact import SEED,N
work=Path(sys.argv[1])
x=np.load(work/'exact.npz')
idx = np.random.default_rng(SEED).choice(N,65536+1536,replace=False)
assert np.array_equal(idx[:1536],x['q']) and np.array_equal(idx[1536:],x['train'])
with (work/'train.i32').open('xb') as f:
    x['train'].astype('<i4').tofile(f)
