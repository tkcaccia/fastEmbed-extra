"""Seal an offline source bundle. Never submit a job or include user data."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
LOCKS = HERE.parents[1] / "resident-paired-20261211/runtime/recovery/locks"
IMAGE = ("docker.io/rapidsai/base@sha256:"
         "dd61559021e5e843c421c787aefdeaca130c1e815d4a9b2267b61e3705e47707")
FIXED = {
    "Rcpp_1.1.2.tar.gz":
    "2746cf2fb188e5f0a84dbf5c8f68915b54564ed33e5754572f174e7b32e7f4f3",
    "float_0.3-4.tar.gz":
    "ef1928c175fe2a6bd366f1f5fa5a00c582049dd1eed46e4a6aef4dea4634ac4a",
    "jsonlite_2.0.0.tar.gz":
    "75eb910c82b350ec33f094779da0f87bff154c232e4ae39c9896a9b89f3ac82d",
    "gpuinfo-source.tar.gz":
    "d2c7aadf6a55f3ed0699dc4d273a6284f101ee6ddbef6131e3a56c5e8a7cbfdb",
}
ROOTS = ["DESCRIPTION", "LICENSE", "NAMESPACE", "configure", "cleanup",
         "inst", "R", "man", "src", "tools"]
PATCH = ("https://conda.anaconda.org/conda-forge/linux-64/"
         "patch-2.8-hb03c661_1002.conda")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def add(archive, name, data, executable=False):
    header = tarfile.TarInfo(name)
    header.size = len(data)
    header.mode = 0o755 if executable else 0o644
    archive.addfile(header, io.BytesIO(data))


def snapshot(root, package):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C",
                                        str(root), *args])

    if Path(git("rev-parse", "--show-toplevel").decode().strip()) != root:
        raise ValueError("Pass a package checkout at its repository root.")
    head = git("rev-parse", "HEAD").decode().strip()
    paths = git("ls-files", "-z", "--cached", "--", *ROOTS)
    extra = git("ls-files", "-z", "--others", "--exclude-standard",
                "--", *ROOTS)
    # A new translation unit/header must be named explicitly before inclusion.
    reviewed = ({"src/nn_cagra_distribution.hpp"} if package == "faissR"
                else {"src/tsne_cuda_input.h",
                      "src/umap_fuzzy_union.h"})
    if package == "faissR" and (root / "src/nn_cagra_adaptive.hpp").exists():
        raise ValueError("Use clean package sources without diagnostic routing headers")
    if set(extra.decode().split("\0")) - reviewed - {""}:
        raise ValueError(f"Review untracked {package} package files first.")
    dirty = bool(git("status", "--porcelain", "--", *ROOTS))
    files = sorted(set((paths + extra).decode().split("\0")) - {""})
    if package == "faissR":
        required = {"src/build-faiss.sh", "src/faissr_console.hpp",
                    "src/vendor/faiss-1.11.0.tar.gz",
                    "src/vendor/Makefile.static", "src/vendor/r-compat.patch"}
        if not required.issubset(files):
            raise ValueError("The bundled Faiss build inputs are missing")
    if f"Package: {package}" not in (root / "DESCRIPTION").read_text().splitlines():
        raise ValueError("Unexpected R package.")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for rel in files:
            path = root / rel
            if (not path.is_file() or path.is_symlink() or
                    not path.resolve().is_relative_to(root)):
                raise ValueError(f"Unsafe or absent package file: {rel}")
            add(archive, f"{package}/{rel}", path.read_bytes(),
                bool(path.stat().st_mode & 0o111))
    return buf.getvalue(), {"base_commit": head, "modified": dirty}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("faissR", "fastEmbedR", "dependencies", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--local-steps", action="store_true",
                        help="Bundle the separate local-coordinate test driver")
    parser.add_argument("--resident-worker", action="store_true",
                        help="Precompile the common graph validator")
    args = parser.parse_args()
    payload = {}
    for name, sha in FIXED.items():
        data = (args.dependencies / name).read_bytes()
        if digest(data) != sha:
            raise ValueError(f"Unrecognized dependency: {name}")
        payload[name] = data
    for kind in ("compiler", "conda", "rapids"):
        lines = (LOCKS / f"{kind}-lock.txt").read_text().splitlines()
        urls = sorted(line for line in lines if line.startswith("https://"))
        if kind == "conda":
            urls = [u for u in urls if not Path(u).name.startswith(
                ("faiss-", "libfaiss-"))]
        if kind == "compiler":
            urls = sorted(urls + [PATCH])
        if not urls or len(set(urls)) != len(urls):
            raise ValueError(f"Invalid {kind} lock")
        payload[kind + ".lock"] = ("\n".join(urls) + "\n").encode()
    for name in ("build.sh", "verify-cubins.py"):
        payload[name] = (HERE / name).read_bytes()
    if args.local_steps:
        probe = HERE.parents[1] / "quality-matched/local-updates"
        payload["build-local.sh"] = (probe / "build.sh").read_bytes()
        for name in ("local-step.cu", "local-plan.hpp"):
            payload[name] = (probe / name).read_bytes()
        for name in ("pair-directory.hpp", "pair-kernel.cuh", "split.cu"):
            payload[name] = (HERE.parent / "blocks" / name).read_bytes()
    if args.resident_worker:
        worker = HERE.parents[1] / "resident-current"
        for name in ("build-validator.sh", "validate-knn.cpp",
                     "validate-library.cpp", "load-validator.R"):
            payload[name] = (worker / name).read_bytes()
    sources = {}
    for package in ("faissR", "fastEmbedR"):
        data, record = snapshot(getattr(args, package).resolve(), package)
        payload[package + ".tar"] = data
        sources[package] = dict(record, sha256=digest(data))
    payload["sources.json"] = (json.dumps(sources, sort_keys=True) + "\n").encode()
    identity = digest(payload["sources.json"])
    manifest = "".join(f"{digest(data)}  {name}\n"
                       for name, data in sorted(payload.items())).encode()
    payload["SHA256SUMS"] = manifest
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    bundle = args.out / "runtime-code.tar"
    with tarfile.open(bundle, "x") as archive:
        for name, data in sorted(payload.items()):
            add(archive, name, data)
    plan = dict(image=IMAGE, sources=sources, source_lock_sha256=identity,
                manifest_sha256=digest(manifest),
                archive_sha256=digest(bundle.read_bytes()),
                restore_sha256=digest((HERE / "restore.sh").read_bytes()))
    text = json.dumps(plan, sort_keys=True, indent=2) + "\n"
    (args.out / "plan.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    os.umask(0o077)
    main()
