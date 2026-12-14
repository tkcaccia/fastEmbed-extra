#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    printf 'Usage: bash %s [SUPPLEMENT.pdf]\n' "$0" >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../../../.." && pwd -P)
pdf=${1:-"$here/../../supplement-evidence/ada-scaling-source-page.pdf"}
python=${PYTHON:-python3}
(cd "$here" && sha256sum --check --strict SHA256SUMS)

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/summary"
tar -xJf "$here/receipts.tar.xz" -C "$work"
for dataset in COIL20 MNIST flow18 imagenet deep1b10m USPS FashionMNIST MetRef Macosko2015_retina TabulaMuris mass41; do
    case "$dataset" in
        COIL20|MNIST|flow18|imagenet|deep1b10m) campaign=core-sweep-main-0e04cca-a1 ;;
        *) campaign=ada-scaling-extension-e4c56cd-a1 ;;
    esac
    receipts="$work/$campaign/$dataset"
    ln -s "$here/slurm-raw.tsv" "$receipts/slurm-raw.tsv"
    "$python" -B "$repo/benchmarks/linux/jss-memory-aware-20261124/summarize-ada-sweep.py" \
        "$dataset" "$receipts" "$work/summary/$dataset" --call-rss --native-workers
done
"$python" -B "$here/verify-pdf.py" "$work" "$pdf"
