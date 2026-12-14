"""Enumerate the resident S2 CPU cases and fixed three-seed comparison."""

import csv
import sys


DATASETS = (
    "COIL20", "USPS", "FashionMNIST", "FlowRepository_FR-FCM-ZYRM_files",
    "flow18", "MNIST", "imagenet", "MetRef", "mass41", "TabulaMuris",
    "Macosko2015_retina",
)
METHODS = {
    "r": (
        "fastembedr_pca", "irlba_pca", "fastembedr_tsne", "rtsne", "fitsne",
        "fastembedr_umap", "fastembedr_umap_binary", "uwot", "uwot_fast_sgd",
        "r_umap",
    ),
    "python": ("sklearn_pca", "sklearn_tsne", "python_opentsne", "python_umap"),
}


def main():
    plan = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    plan.writerow(("dataset", "runner", "method", "seed", "workers", "timeout_s"))
    for dataset in DATASETS:
        for seed in (42, 43, 44):
            for runner, methods in METHODS.items():
                for method in methods:
                    plan.writerow((dataset, runner, method, seed, 4, 7200))


if __name__ == "__main__":
    main()
