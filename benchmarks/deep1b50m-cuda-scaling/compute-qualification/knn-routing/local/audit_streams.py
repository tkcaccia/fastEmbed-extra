"""Check that every packed stream has the expected original row order."""
from pathlib import Path
import sys
import numpy as np

src, ref, dest = map(Path, sys.argv[1:])
x = np.memmap(src,"<f4","r",offset=8,shape=(1_000_000,96))
masks = np.fromfile(ref/"masks","u1")
count = 0
for j in range(5):
    name = "all.queries" if j == 4 else f"{j}.queries"
    y = np.memmap(dest/name,"<f4","r").reshape(-1,96)
    pos = 0
    for first in range(0, len(x), 4096):
        rows = x[first:first+4096]
        if j < 4:
            rows = rows[(masks[first:first+len(rows)] & (1 << j)) != 0]
        if not np.array_equal(y[pos:pos+len(rows)], rows):
            raise ValueError(f"misaligned rows at {name}/{first}")
        pos += len(rows)
    if pos != len(y):
        raise ValueError(f"wrong row count in {name}")
    if j < 4:
        count += pos
    print(name, pos, "ordered rows verified")
print("query visits saved",1-count/(4*len(x)))
