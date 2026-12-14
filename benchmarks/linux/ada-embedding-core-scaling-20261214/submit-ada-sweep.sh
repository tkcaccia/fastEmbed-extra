#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
export LC_ALL=C TZ=UTC

if [[ $# != 4 || ( "$1" != --preview && "$1" != --submit ) ]]; then
    printf 'Usage: %s --preview|--submit CONTROLS VERIFIED_RUNTIME NEW_RUN\n' "$0" >&2
    exit 2
fi
mode=$1
controls=$(realpath -e -- "$2")
runtime=$(realpath -m -- "$3")
campaign=$(realpath -m -- "$4")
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

if [[ "$mode" == --submit ]]; then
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
    ledger="$campaign/submission.tsv"
    (set -o noclobber; printf '%s\n' $'dataset\tbound_cores\tallocated_cpus\tmemory_mib\twall_time\tphase\tarray_slots\tarray_job_id\tdependency' > "$ledger")
fi

previous=
plan_index=0
while IFS=$'\t' read -r dataset workers allocation memory wall; do
    [[ "$dataset" == dataset ]] && continue
    out="$campaign/$dataset/core-$workers"
    if [[ "$mode" == --submit ]]; then
        mkdir -p -- "$campaign/$dataset"
        mkdir -- "$out"
    fi
    for phase in first repeats; do
        if [[ "$phase" == first ]]; then slots=0,3%1; else slots=1,2,4,5%1; fi
        dependency=()
        if [[ -n "$previous" ]]; then dependency=(--dependency="afterany:$previous"); fi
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
            previous="PREVIEW_JOB_$plan_index"
        else
            reply=$("${command[@]}")
            job_id=${reply%%;*}
            if [[ ! "$job_id" =~ ^[1-9][0-9]*$ ]]; then
                printf 'Unrecognized sbatch response for %s, %s cores, phase %s: %s\n' \
                    "$dataset" "$workers" "$phase" "$reply" >&2
                exit 1
            fi
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$dataset" "$workers" "$allocation" "$memory" "$wall" "$phase" \
                "$slots" "$job_id" "${previous:--}" >> "$ledger"
            previous="$job_id"
        fi
    done
done < "$controls/cases.tsv"

if [[ "$mode" == --submit ]]; then cat -- "$ledger"; fi
