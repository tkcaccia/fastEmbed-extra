#!/usr/bin/env bash
set -euo pipefail
code=$1
base=$2
overlay=$3
out=$4
test ! -e "$out"
tmp=$(mktemp -d /tmp/fer-blackwell-consumer.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
python -B "$code/overlay.py" check-base "$base"
python -B "$code/base/materialize.py" "$base" "$tmp/base" 90
tar -xf "$tmp/base/runtime.tar" -C "$tmp" r
(cd "$tmp/r" && sha256sum -c library.sha256)
python -B "$code/overlay.py" install "$overlay" "$tmp/r" "$tmp/pkgs"
(cd "$tmp/r" && sha256sum -c library.sha256)
mkdir "$tmp/final"
tar -C "$tmp" -cf "$tmp/final/runtime.tar" r
(cd "$tmp/final" && sha256sum runtime.tar > runtime.sha256)
cp "$tmp/r/library.sha256" "$tmp/r/source-lock.tsv" "$tmp/r/input.json"    "$tmp/r/input-evaluation.f32" "$tmp/final/"
cp "$overlay/overlay-completed.json" "$tmp/final/blackwell-overlay-receipt.json"
printf '0\n' > "$tmp/final/exit-code"
mv -- "$tmp/final" "$out"
