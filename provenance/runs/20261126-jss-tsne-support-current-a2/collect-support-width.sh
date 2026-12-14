#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]]
out=$1
mkdir "$out"
: "${ADA_SSH_TARGET:?Set ADA_SSH_TARGET to the SSH profile for your Ada login}"
: "${ADA_CASE_ROOT:?Set ADA_CASE_ROOT to the reused historical run path}"
[[ "$ADA_CASE_ROOT" =~ ^/[A-Za-z0-9/_-]+$ ]]
ssh_args=(-o ConnectTimeout=10 -o BatchMode=yes -o StrictHostKeyChecking=yes
    "$ADA_SSH_TARGET")
ssh "${ssh_args[@]}" \
    'sacct -X -n -P -j 1688380 --format=JobIDRaw,JobID,State,ExitCode,AllocCPUS,Elapsed,NodeList' \
    > "$out/accounting.tsv"
dataset=(COIL20 MNIST MetRef)
awk -F'|' '$2 ~ /^1688380_[0-2]$/ && $3 == "COMPLETED" && $4 == "0:0" {print $1, $2}' \
    "$out/accounting.tsv" |
while read -r id task; do
    [[ $id =~ ^[0-9]+$ && $task =~ ^1688380_[0-2]$ ]]
    name=${dataset[${task##*_}]}
    ssh "${ssh_args[@]}" bash -s -- "$name" "$id" "$ADA_CASE_ROOT" <<'REMOTE' | tar -xf - -C "$out"
set -euo pipefail
cd -- "$3"
test "$(cat "$1/terminal")" = "$2"
test "$(cat "$1/exit-code")" = 0
tar -cf - "$1"/{terminal,exit-code,affinity.json,manifest.csv,input.sha256,source-lock.tsv,image.sha256,ada-image-verified.tsv,hardware.json,common.sha256,preparation.json,s{42,43,44}-k{30,90}.json}
REMOTE
done
