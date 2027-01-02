#!/usr/bin/env python3
"""Check Figure 6 source trees offline. No checkout, install or GPU is needed."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile


LOCK = (Path(__file__).resolve().parents[1] /
        "manuscript/jss/replication/figure6-current/source-locks.csv")
COHORTS = ("resident-knn", "resident-tsne", "resident-umap", "file-backed")


def git(repo, *args, data=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_REPLACE_OBJECTS="1", GIT_NO_LAZY_FETCH="1",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.run(["git", "-C", repo, *args], check=True, input=data,
                          stdout=subprocess.PIPE, env=env).stdout.decode().strip()


def patched_tree(repo, revision, patch):
    # Keep the patches and their Git objects out of both input repositories.
    with tempfile.TemporaryDirectory() as path:
        git(path, "clone", "--quiet", "--local", "--shared", "--bare", repo, ".")
        git(path, "read-tree", revision)
        git(path, "apply", "--cached", "-", data=patch)
        return git(path, "write-tree")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("faissR", type=Path)
    args.add_argument("fastEmbedR", type=Path)
    args.add_argument("patches", type=Path, nargs="?",
                      help="Directory containing all three historical patches")
    cfg = args.parse_args()
    repos = {key: getattr(cfg, key).resolve(strict=True) for key in ("faissR", "fastEmbedR")}
    pending = {(c, p) for p in repos for c in COHORTS}
    verified = 0
    with LOCK.open(newline="", encoding="utf-8") as src:
        for row in csv.DictReader(src):
            key = row["cohort"], row["package"]
            pending.remove(key)
            name = "-".join(key)
            repo = repos[key[1]]
            public = row["exact_public_commit"]
            revision = public or row["base_commit"]
            if not re.fullmatch("[0-9a-f]{40}", revision):
                raise ValueError(f"{name}: malformed revision")
            git(repo, "merge-base", "--is-ancestor", revision, "refs/heads/main")
            if public:
                tree = git(repo, "rev-parse", revision + "^{tree}")
            elif cfg.patches is None:
                print(name, "base verified, historical patch required")
                continue
            else:
                patch = (cfg.patches / (name + ".patch")).read_bytes()
                if hashlib.sha256(patch).hexdigest() != row["patch_sha256"]:
                    raise ValueError(f"{name}: historical patch checksum mismatch")
                tree = patched_tree(repo, revision, patch)
            if tree != row["tested_tree"]:
                raise ValueError(f"{name}: tested tree mismatch")
            print(name, tree, "public" if public else "reconstructed")
            verified += 1
    if pending or verified != (5 if cfg.patches is None else 8):
        raise ValueError("Incomplete or inconsistent Figure 6 source inventory")
    print(f"{verified}/8 exact trees verified, {8 - verified} require historical patches.")


if __name__ == "__main__":
    main()
