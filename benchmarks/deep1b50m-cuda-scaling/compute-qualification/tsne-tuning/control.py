"""Build a matched t-SNE control from a clean, disposable source snapshot."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import shutil

parser = ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["weighted", "serial"])
parser.add_argument("source", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
source = args.source.resolve()
dest = args.destination.resolve()
if dest.exists() or source in dest.parents or not (source / "DESCRIPTION").is_file():
    parser.error("choose a package source and a new, separate output directory")

changes = {
    "weighted": (
        "tsne_neighbors.cpp",
        "bool uniform = n_components == 2 && perplexity == k;",
        "bool uniform = false;",
    ),
    "serial": (
        "tsne_neighbors.cpp",
        "uploads.emplace_back(std::async(std::launch::async,",
        "uploads.emplace_back(std::async(std::launch::deferred,",
    ),
}
name, old, new = changes[args.mode]
target = Path("src") / name
original = (source / target).read_text()
if original.count(old) != 1:
    parser.error("unexpected source version")
changed = original.replace(old, new)
if args.mode == "serial":
    if changed.count('"concurrent_cuda_shards"') != 1:
        parser.error("unexpected upload metadata")
    changed = changed.replace('"concurrent_cuda_shards"', '"serial_cuda_shards"')
shutil.copytree(source, dest, ignore=shutil.ignore_patterns(
    ".git", "*.o", "*.so", "*.dll", "*.dylib", "*.a", "*.Rcheck"))
(dest / target).write_text(changed)
print(json.dumps(dict(mode=args.mode, changed_file=str(target),
    original=sha256(original.encode()).hexdigest(),
    control=sha256(changed.encode()).hexdigest())))
