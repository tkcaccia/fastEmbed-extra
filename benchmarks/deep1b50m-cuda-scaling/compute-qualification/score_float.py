"""Compare the float32 epoch accumulator with immediate and fixed-point updates."""
import sys
from pathlib import Path
from quality import measure, read_source, require, store
import hashlib

def run(fbin, start, original, output):
    original, output = Path(original), Path(output)
    files = {p.stem: p for d in [original, output] for p in d.glob("*.f32")}
    require(set(files)=={f"{m}-{i}" for i in (42,43,44)
                         for m in ("sync","immediate","float")}, "Expected nine fits")
    result = measure(read_source(Path(fbin),1000000),files,1000000)
    result["inputs"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in [original/"input.ids",original/"input.dist",Path(start)]}
    store(output/"scores.json",result)

if __name__ == "__main__":
    run(*sys.argv[1:])
