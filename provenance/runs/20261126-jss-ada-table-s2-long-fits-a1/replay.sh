#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]]
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
terminal="$here/../20261126-jss-ada-cpu-terminal-a46"
mkdir "$1"
out=$(realpath "$1")
[[ ! -s "$here/SHA256SUMS" ]] || (cd "$here" && sha256sum -c --strict --quiet SHA256SUMS)
bash "$terminal/replay.sh" "$out/terminal"
for name in seed-cases.csv method-cells.csv completion-audit.csv; do
    cmp "$terminal/$name" "$out/terminal/$name"
done
cmp "$terminal/table-s2.tex" "$out/terminal/cpu-runtime-table.tex"
export MPLCONFIGDIR="$out/mpl"
python3 -B "$repo/manuscript/jss/analysis/render_ada_timing_figures.py" \
    --audit "$out/terminal" --output "$out/display" --table "$out/display-table.tex"
cmp "$out/display-table.tex" "$repo/manuscript/jss/generated/ada-cpu-runtime-table.tex"
for name in pca tsne umap; do
    cmp "$out/display/ada_cpu_timing_$name.pdf" "$repo/manuscript/jss/figures/ada_cpu_timing_$name.pdf"
done
