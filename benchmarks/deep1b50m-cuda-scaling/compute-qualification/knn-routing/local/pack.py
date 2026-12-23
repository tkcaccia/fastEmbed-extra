"""Pack each routed query stream once. Preserve original query and batch order."""
from pathlib import Path
import sys
import numpy as np

src, ref, dest = map(Path, sys.argv[1:])
dest.mkdir()
x = np.memmap(src, "<f4", "r", offset=8, shape=(1_000_000,96))
masks = np.fromfile(ref/"masks", "u1")
if len(masks)!=len(x) or not np.all((masks > 0) & (masks < 16)):
    raise ValueError("incorrect masks")
for j in range(4):
    path = dest / f"{j}.queries"
    count = 0
    with path.open("xb") as f:
        for lo in range(0,len(x),4096):
            keep = masks[lo:lo+4096] & (1 << j) != 0
            batch = x[lo:lo+4096][keep]
            batch.tofile(f)
            count += len(batch)
    if path.stat().st_size != 384*count:
        raise ValueError("short stream")
    print(j, count, path.stat().st_size, flush=True)
