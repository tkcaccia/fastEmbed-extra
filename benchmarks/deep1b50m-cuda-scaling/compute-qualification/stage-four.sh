#!/usr/bin/env bash
# Assemble the four-card scripts offline. Do not copy inputs or build outputs.
set -euo pipefail
umask 077
if [[ $# != 1 ]]; then
    echo "usage: bash stage-four.sh NEW_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$1"
out=$(cd "$1" && pwd)
mkdir "$out/planner-check"
cd "$here"

stage() {
    local src=$1 dest=${2:-${1##*/}} sha
    [[ -f "$src" && -s "$src" && ! -e "$out/$dest" ]]
    sha=$(sha256sum < "$src")
    printf '%s  %s\n' "${sha%% *}" "$dest" >> "$out/SHA256SUMS"
    cp -- "$src" "$out/$dest"
}

for src in monitor.py protocol.R scale.R runtime/restore.sh publish_worker.py \
    paired-worker.sh score_scale.py pair-local.sh pair-pack.R blocks/repack.py \
    ../quality-matched/{run.sh,native.R,quality.py} \
    ../quality-matched/local-updates/{worker.sh,run.py,check.py}; do
    stage "$src"
done
stage blocks/score.py pair-score.py
for src in planner-check/{audit.R,run.R,verify.py}; do
    stage "$src" "$src"
done
cd "$out"
sha256sum --strict -c SHA256SUMS
sha256sum SHA256SUMS
