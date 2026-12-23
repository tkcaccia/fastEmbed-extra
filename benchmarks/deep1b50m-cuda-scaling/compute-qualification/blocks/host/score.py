"""Use the same 2,000-row evaluation sample as the matched CUDA controls."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "quality-matched"))
from quality import measure, read_source, require, store

source, inputs, run, previous = map(Path, sys.argv[1:])
n = 1_000_000
x = read_source(source, n)
prefix = json.loads(source.with_name("features.json").read_text())["prefixes"][str(n)]
digest = hashlib.sha256(memoryview(x).cast("B")).hexdigest()
require(digest == prefix["sha256"], "wrong Deep1B input")
control = json.loads((previous / "scores.json").read_text())
files = {p.stem: p for p in run.glob("*.f32") if p.is_file()}
require("row1-42" in files, "missing completed one-part reference")
require(any(line.startswith(control["inputs"]["control-start.f32"] + "  ")
            for line in (run / "inputs.sha256").read_text().splitlines()),
        "different starting coordinates")
for name in ("sync-42", "immediate-42"):
    files[name] = previous / (name + ".f32")
scores = measure(x, files, n)
require(scores["zero_based_rows_sha256"] == control["zero_based_rows_sha256"],
        "different scoring sample")
for name in ("sync-42", "immediate-42"):
    old = control["layouts"][name]
    new = scores["layouts"][name]
    require(old["sha256"] == new["sha256"], "different CUDA control")
    for k in (10, 30, 100):
        require(new["metrics"][k] == old["metrics"][str(k)],
                "CUDA control score does not reproduce")
scores["prefix_sha256"] = digest
scores["initialization_sha256"] = control["inputs"]["control-start.f32"]
scores["host_files"] = {f: hashlib.sha256((inputs / f).read_bytes()).hexdigest()
                        for f in ("ids", "ptr", "weights")}
store(run / "scores.json", scores)
for name, result in scores["layouts"].items():
    print(name, result["metrics"][30], result["minimum"], result["maximum"])
