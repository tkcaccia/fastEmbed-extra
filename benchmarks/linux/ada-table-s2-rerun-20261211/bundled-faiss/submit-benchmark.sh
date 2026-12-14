#!/usr/bin/env bash
# Run after the bundled runtime and source inputs have passed Ada qualification.
set -Eeuo pipefail
umask 077
export TZ=UTC LC_ALL=C
campaign=$(realpath -e -- "$1")
runtime=$(realpath -e -- "$2")
inputs=$(realpath -e -- "$3")
[[ "$campaign" == /scratch/firenze/NN/benchmarks/ada-table-s2-bundled-* &&
   "$runtime" == "$campaign/runtime-results/build-"* &&
   "$inputs" == /scratch/firenze/NN/fastembedr-jss-memory-aware-20261124/comparator-inputs-a1 ]]
bench="$campaign/benchmark"
cd "$bench"
[[ ! -e "$campaign/submission.tsv" ]]
grep -Eq $'^[0-9]+\tverified\t0$' "$runtime/terminal.tsv"
grep -Fxq 'Bundled native Faiss checked.' "$runtime/faiss-library-verified.txt"
if grep -Eq 'libfaiss([_.-]|\.so)|libmkl[^[:space:]]*\.so' "$runtime/faissR.ldd"; then
    printf 'Unexpected external Faiss or MKL in the CPU benchmark runtime.\n' >&2
    exit 1
fi
grep -Eq $'^[0-9]+\tverified\t0$' "$campaign/input-verification/terminal.tsv"
cmp -- source-lock.tsv "$runtime/source-lock.tsv"
sha256sum --check --strict --quiet checksums.sha256
sha=$(awk '$2 == "runtime-overlay.img" {print $1}' "$runtime/runtime.sha256")
stamp=$(stat -Lc '%d:%i:%s:%y:%z' "$runtime/runtime-overlay.img")
[[ "$sha" =~ ^[0-9a-f]{64}$ ]]
printf '%s\t%s\n' "$sha" "$stamp" > runtime-binding.tsv
sha256sum runtime-binding.tsv >> checksums.sha256
mkdir cases group-results

printf 'phase\tjob_id\tindices\tdependency\n' | tee "$campaign/submission.tsv"
pilot=$(sbatch --parsable --array=0,2,5,6,10%4 --output="$bench/slurm-%A_%a.log" \
    "$bench/group.sbatch" "$campaign" "$runtime" "$inputs")
[[ "$pilot" =~ ^[0-9]+$ ]]
printf 'qualification_cases\t%s\t0,2,5,6,10%%4\tverified runtime and inputs\n' "$pilot" \
    | tee -a "$campaign/submission.tsv"

gate=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$pilot" \
    --output="$campaign/qualification-%j.log" "$campaign/qualification-recipe/qualify.sbatch" "$campaign")
[[ "$gate" =~ ^[0-9]+$ ]]
printf 'qualification_review\t%s\t-\tafterok:%s\n' "$gate" "$pilot" \
    | tee -a "$campaign/submission.tsv"

full=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$gate" \
    --array=1,3-4,7-9,11-153%8 --output="$bench/slurm-%A_%a.log" \
    "$bench/group.sbatch" "$campaign" "$runtime" "$inputs")
[[ "$full" =~ ^[0-9]+$ ]]
printf 'remaining_cases\t%s\t1,3-4,7-9,11-153%%8\tafterok:%s\n' "$full" "$gate" \
    | tee -a "$campaign/submission.tsv"

report=$(sbatch --parsable --dependency="afterany:$pilot:$gate:$full" \
    --output="$campaign/report-%j.log" "$campaign/report-recipe/report.sbatch" "$campaign")
[[ "$report" =~ ^[0-9]+$ ]]
printf 'report\t%s\t-\tafterany:%s:%s:%s\n' "$report" "$pilot" "$gate" "$full" \
    | tee "$campaign/report-submission.tsv"
