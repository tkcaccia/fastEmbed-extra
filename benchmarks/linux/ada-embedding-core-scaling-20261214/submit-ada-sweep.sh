#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
export LC_ALL=C TZ=UTC

if [[ $# -lt 4 || $# -gt 5 ||
      ( "$1" != --preview && "$1" != --submit && "$1" != --continue ) ]]; then
    printf 'Usage: %s --preview|--submit|--continue CONTROLS VERIFIED_RUNTIME RUN [GROUPS]\n' "$0" >&2
    exit 2
fi
mode=$1
controls=$(realpath -e -- "$2")
runtime=$(realpath -m -- "$3")
campaign=$(realpath -m -- "$4")
groups=${5:-}
if [[ "$mode" == --preview ]]; then
    groups=${groups:-108}
else
    groups=${groups:-30}
fi
[[ "$groups" =~ ^[1-9][0-9]{0,2}$ && "$groups" -le 108 ]]
(cd "$controls" && sha256sum --strict --quiet -c controls.sha256)

# Check the whole sealed plan before handing the first allocation to Slurm.
awk -F '\t' '
    NR == FNR {
        if (FNR > 1) {
            if ($1 in datasets) exit 1
            datasets[$1] = 1
            input_count++
        }
        next
    }
    FNR == 1 { next }
    {
        key = $1 FS $2
        if (NF != 5 || !($1 in datasets) || key in seen ||
            $2 !~ /^(1|2|4|8|12|16|24|32|40)$/ || $3 !~ /^[1-9][0-9]*$/ ||
            $4 !~ /^[1-9][0-9]*$/ || $5 !~ /^[0-9][0-9]:[0-5][0-9]:[0-5][0-9]$/) exit 1
        expected = $1 == "deep1b10m" ? 40 : $2 + 0
        if ($1 == "FlowRepository_FR-FCM-ZYRM_files" && expected < 8) expected = 8
        if ($3 != expected || $3 > 40) exit 1
        seen[key] = 1
        case_count++
    }
    END { if (input_count != 12 || case_count != 108) exit 1 }
' "$controls/inputs.tsv" "$controls/cases.tsv"

if [[ "$mode" != --preview ]]; then
    for path in "$controls" "$runtime" "$campaign"; do
        [[ -d "$path" && "$path" == /scratch/firenze/NN/* && "$path" != *[,$'\n':]* ]]
    done
    grep -Eq $'^[0-9]+\tverified\t0$' "$runtime/terminal.tsv"
    cmp -- "$campaign/source-lock.tsv" "$runtime/source-lock.tsv"
    IFS=$'\t' read -r overlay_sha overlay_stamp < "$campaign/runtime-binding.tsv"
    overlay="$runtime/runtime-overlay.img"
    [[ "$overlay_sha" =~ ^[a-f0-9]{64}$ &&
       -s "$overlay" && "$(stat -Lc '%a' -- "$overlay")" == 444 ]]
    observed=$(stat -Lc '%d:%i:%s:%y:%z' -- "$overlay")
    [[ "${overlay_stamp#*:}" == "${observed#*:}" ]]
    awk -v hash="$overlay_sha" '$1 == hash && $2 == "runtime-overlay.img" { found++ }
        END { exit found != 1 }' "$runtime/runtime.sha256"

    # Command options fix the Ada placement. Discard inherited GPU requests.
    unset SBATCH_GRES SBATCH_GRES_FLAGS SBATCH_GPUS SBATCH_GPUS_PER_NODE \
        SBATCH_GPUS_PER_SOCKET SBATCH_GPUS_PER_TASK SBATCH_CPUS_PER_GPU SBATCH_MEM_PER_GPU
    # Count expanded array tasks when checking the live account limit.
    limit=$(sacctmgr --noheader --parsable2 show assoc where user="$USER" \
        account=immunology partition=ada format=MaxSubmitJobs)
    [[ "$limit" =~ ^[1-9][0-9]*$ ]]
    pending=$(squeue --array --noheader --user "$USER" --account immunology \
        --format='%i')
    used=$(awk 'NF {n++} END {print n+0}' <<<"$pending")
    allowed=$(( (limit - used - 12) / 6 ))
    if (( allowed < 1 )); then
        printf 'Ada submission slots are occupied (%s of %s).\n' "$used" "$limit" >&2
        exit 75
    fi
    if (( groups > allowed )); then groups=$allowed; fi

    exec 9>"$campaign/submission.lock"
    flock -n 9
    ledger="$campaign/submission.tsv"
    if [[ "$mode" == --submit ]]; then
        (set -o noclobber; printf '%s\n' $'dataset\tbound_cores\tallocated_cpus\tmemory_mib\twall_time\tphase\tarray_slots\tarray_job_id\tdependency\tlane\tscheduler_dependency' > "$ledger")
    else
        # A durable ledger entry is required before a group can be skipped.
        python3 -B - "$controls" "$ledger" <<'PYTHON'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from ada_accounting import read_submissions
submissions = read_submissions(Path(sys.argv[2]))
if len(submissions) % 2 != 0:
    raise SystemExit("Incomplete allocation group. Check its jobs before continuing.")
PYTHON
    fi
fi

declare -A previous=() submitted=() retired=()
if [[ "$mode" == --continue ]]; then
    while IFS=$'\t' read -r dataset workers _ _ _ phase _ job _ lane _; do
        [[ "$dataset" == dataset ]] && continue
        [[ "$lane" == deep1b || "$lane" == other ]]
        previous[$lane]=$job
        submitted["$dataset/$workers/$phase"]=1
    done < "$ledger"
    # A completed array can age out before the next submission window.
    # Require terminal accounting for its exact task set before omitting it.
    for tail in "${previous[@]}"; do
        if awk -F_ -v job="$tail" '$1 == job {found=1} END {exit !found}' <<<"$pending"; then
            continue
        fi
        accounting=$(sacct --allocations --noheader --parsable2 \
            --jobs "$tail" --format=JobID,State)
        if ! awk -F'|' -v job="$tail" '
            $1 ~ ("^" job "_[1245]$") &&
            $2 ~ /^(BOOT_FAIL|CANCELLED|COMPLETED|DEADLINE|FAILED|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|TIMEOUT)([ +]|$)/ {
                done[$1] = 1
            }
            END { exit length(done) != 4 }
        ' <<<"$accounting"; then
            printf 'Waiting for terminal accounting for previous Ada array %s.\n' "$tail" >&2
            exit 75
        fi
        retired[$tail]=1
    done
fi

plan_index=0
admitted=0
priority_cases() {
    for width in 1 40 2 4 8 12 16 24 32; do
        awk -F '\t' -v width="$width" '$2 == width' "$controls/cases.tsv"
    done
}
while IFS=$'\t' read -r dataset workers allocation memory wall; do
    if [[ -n ${submitted["$dataset/$workers/first"]:-} ]]; then
        [[ -n ${submitted["$dataset/$workers/repeats"]:-} ]]
        continue
    fi
    if (( admitted >= groups )); then break; fi
    lane=other
    [[ "$dataset" != deep1b10m ]] || lane=deep1b
    out="$campaign/$dataset/core-$workers"
    if [[ "$mode" != --preview ]]; then
        mkdir -p -- "$campaign/$dataset"
        mkdir -- "$out"
    fi
    for phase in first repeats; do
        if [[ "$phase" == first ]]; then slots=0,3%1; else slots=1,2,4,5%1; fi
        dependency=()
        predecessor=${previous[$lane]:--}
        actual=-
        if [[ "$predecessor" != - && -z ${retired[$predecessor]:-} ]]; then
            actual=$predecessor
            dependency=(--dependency="afterany:$actual")
        fi
        command=(sbatch --parsable --account=immunology --partition=ada --nodes=1 --ntasks=1
            --cpus-per-task="$allocation" --mem="${memory}M" --time="$wall"
            --array="$slots" --chdir="$out" --output="$out/slurm-%A_%a.log"
            "${dependency[@]}" "$controls/sweep-ada.sbatch" "$controls" "$runtime"
            "$dataset" "$workers")
        plan_index=$((plan_index + 1))
        if [[ "$mode" == --preview ]]; then
            printf '%s\t%s\t%s\t' "$plan_index" "$phase" "$dataset"
            printf '%q ' "${command[@]}"
            printf '\n'
            previous[$lane]="PREVIEW_JOB_$plan_index"
        else
            reply=$("${command[@]}")
            job_id=${reply%%;*}
            if [[ ! "$job_id" =~ ^[1-9][0-9]*$ ]]; then
                printf 'Unrecognized sbatch response for %s, %s cores, phase %s: %s\n' \
                    "$dataset" "$workers" "$phase" "$reply" >&2
                exit 1
            fi
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$dataset" "$workers" "$allocation" "$memory" "$wall" "$phase" \
                "$slots" "$job_id" "$predecessor" "$lane" "$actual" >> "$ledger"
            previous[$lane]=$job_id
        fi
    done
    admitted=$((admitted + 1))
done < <(priority_cases)

if [[ "$mode" != --preview ]]; then cat -- "$ledger"; fi
