"""Validate every output, then score a common sample independently of R."""
import sys
from pathlib import Path
import numpy as np
from quality import measure, read_source, require, store

def main():
    mode, file, n, output = sys.argv[1:]
    n = int(n)
    if mode == "start":
        y = np.random.default_rng(42).random((n, 2), dtype=np.float32)
        with Path(output).open('xb') as f:
            (20 * y - 10).tofile(f)
        return
    require(mode == "score", "expected start or score")
    layouts = {p.stem: p for p in Path(".").glob("*-*.f32")}
    required = {f"{arm}-{m}" for m in (1,2,4) for arm in
                ("tsne-750-1024","tsne-750-256","graph-200","host-200","fresh-200")}
    require(layouts and not set(layouts)-required, "Unexpected layouts")
    result = measure(read_source(Path(file), n), layouts, n)
    result["missing"] = sorted(required-set(layouts))
    store(Path(output), result)
    require(not result["missing"], "Some full schedules failed")

if __name__ == "__main__":
    main()
