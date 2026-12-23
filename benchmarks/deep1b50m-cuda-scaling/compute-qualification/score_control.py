"""Score each full matched optimizer fit and fingerprint the graph and start."""
from pathlib import Path
import sys
import hashlib
from quality import measure, read_source, require, store

def run(fbin, start, work):
    work = Path(work)
    paths = {f.stem: f for f in work.glob("*.f32")}
    require(set(paths) == {f"{a}-{s}" for a in ("sync","immediate")
                           for s in (42,43,44)}, "Missing or unexpected fit")
    result = measure(read_source(Path(fbin), 1000000), paths, 1000000)
    result["inputs"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in [work/"input.ids",work/"input.dist",Path(start)]}
    store(work/"scores.json",result)

if __name__ == "__main__":
    run(*sys.argv[1:])
