"""Run on an existing, exclusively allocated node. Does not submit or rent."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import shutil
import subprocess
import sys

from check import ARMS, digest, here, require, store

comp = here.parent.parent / "compute-qualification"
monitor = comp / "monitor.py"
score = comp / "blocks" / "score.py"
if (here / "pair-score.py").is_file():
    monitor = here / "monitor.py"
    score = here / "pair-score.py"
py = [sys.executable, "-Bs"]


def prefix_digest(path, rows):
    h = sha256()
    with path.open("rb") as f:
        n, cols = struct.unpack("<ii", f.read(8))
        require(n >= rows and cols == 96, "wrong Deep1B dimensions")
        left = 4 * rows * cols
        while left:
            data = f.read(min(left, 1 << 22))
            require(data, "short input")
            h.update(data)
            left -= len(data)
    return h.hexdigest()


def cases(seeds):
    tags = list(ARMS.values())
    for i, seed in enumerate(seeds):
        # Counterbalance order by seed, retaining both controls in every run.
        for parts, barriers in (tags if i % 2 == 0 else reversed(tags)):
            yield f"{seed}:{parts}:{barriers}"


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("driver", type=Path)
    p.add_argument("graph", type=Path)
    p.add_argument("init", type=Path)
    p.add_argument("fbin", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--allocated", type=int, choices=(1, 2, 4, 8), required=True)
    p.add_argument("--cards", nargs="+", type=int, choices=(1, 2, 4, 8), required=True)
    p.add_argument("--placement", nargs="+", choices=("owner", "ordinal"), default=["owner"])
    p.add_argument("--seed", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--timeout", type=int, default=240, help="seconds per monitored worker")
    p.add_argument("--prefix-sha256", required=True, help="expected hash of the feature bytes")
    p.add_argument("--csr", type=Path, help="optional one-step control from directed CSR")
    p.add_argument("--one-card", type=Path, help="previous one-card scores from the same allocation")
    p.add_argument("--source-manifest", type=Path, help="build receipt")
    p.add_argument("--runtime-path", help="native process library path only")
    a = p.parse_args()
    require(2000 <= a.n <= 50000000 and 1 <= a.timeout <= 7200, "size or timeout")
    require((1 in a.cards or a.one_card) and max(a.cards) <= a.allocated, "missing control or GPU")
    require(all(len(set(v)) == len(v) for v in (a.cards, a.placement, a.seed)), "duplicates")
    require(all(0 <= s <= 2147483647 for s in a.seed), "bad seed")
    require(not a.csr or (42 in a.seed and a.csr.stat().st_size == 8 * a.n), "CSR control")
    if a.one_card:
        control = json.loads(a.one_card.read_text())
        require(control["rows"] == a.n and control["seed"] == 4771 and
                all(f"{arm}-{s}" in control["layouts"] for s in a.seed
                    for arm in ("tile1", "tile4")), "wrong one-card controls")
    require(a.init.stat().st_size == a.n * 8 and not a.output.exists(), "start or output")
    require(prefix_digest(a.fbin, a.n) == a.prefix_sha256, "Deep1B prefix changed")
    paths = [a.driver.resolve(), a.init,
             *(a.graph / f"graph.{k}.u64" for k in ("pairs", "tiles", "offsets"))]
    signatures = [digest(f) for f in paths]
    out = a.output.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    store(out / "inputs.json", dict(rows=a.n, feature_sha256=a.prefix_sha256,
        sha256=dict(zip(("binary", "initial", "pairs", "tiles", "offsets"), signatures)),
        seeds=a.seed, cards=a.cards, allocated=a.allocated, placement=a.placement))
    pyroot = here if (here / "quality.py").is_file() else here.parent
    env = dict(os.environ, PYTHONPATH=str(pyroot), OPENBLAS_NUM_THREADS="1")
    runtime = ["env", "LD_LIBRARY_PATH=" + a.runtime_path] if a.runtime_path else []
    manifest = digest(a.source_manifest) if a.source_manifest else None
    results = []
    for where in a.placement:
        for cards in a.cards:
            fit = out / f"{where}-{cards}"
            fit.mkdir()
            if manifest:
                require(digest(a.source_manifest) == manifest, "changed build identity")
                shutil.copyfile(a.source_manifest, fit / "source.sha256")
            shutil.copyfile(out / "inputs.json", fit / "inputs.json")
            subprocess.run([*py, monitor, "--cards", str(a.allocated),
                "--out", fit / "watch", "--timeout", str(a.timeout), "--", *runtime, paths[0],
                a.graph, a.init, fit, str(a.n), "200", f"--cards={cards}", where,
                *cases(a.seed)], env=env, check=True)
            subprocess.run([*py, score, a.fbin, str(a.n), fit],
                           env=env, check=True)
            results.append(fit)
    require(signatures == [digest(f) for f in paths], "input changed")
    require(prefix_digest(a.fbin, a.n) == a.prefix_sha256, "features changed")
    extra = ["--csr", a.csr] if a.csr else []
    if a.one_card:
        extra.extend(["--one-card", a.one_card])
    subprocess.run([*py, here / "check.py", out / "complete.json", str(a.n),
                    *results, *extra], env=env, check=True)
    data = json.loads((out / "complete.json").read_text())
    require({(r["placement"],r["cards"]) for r in data["runs"]} ==
            {(w,c) for w in a.placement for c in a.cards}, "missing rank or placement")
    require(all(r["seeds"] == sorted(a.seed) for r in data["runs"]), "missing seed")
    files = [out / "inputs.json", out / "complete.json"]
    for fit in results:
        files += [fit / "scores.json", fit / "inputs.json", fit / "watch/worker.log",
                  fit / "watch/resource-audit.json"]
        if manifest:
            require(digest(fit / "source.sha256") == manifest, "mismatched source")
            files.append(fit / "source.sha256")
    store(out / "verified.json", {str(f.relative_to(out)): digest(f) for f in files})


if __name__ == "__main__":
    main()
