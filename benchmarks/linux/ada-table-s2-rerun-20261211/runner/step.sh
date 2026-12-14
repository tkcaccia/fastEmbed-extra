#!/usr/bin/env bash
# Capture the exact srun step for each independently measured seed.
set -euo pipefail
local_case=$1
shift
[[ ${SLURM_STEP_ID:?} =~ ^[0-9]+$ ]]
printf '%s.%s\n' "$SLURM_JOB_ID" "$SLURM_STEP_ID" > "$local_case/slurm-step-id"
awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status > "$local_case/cpu-mask"
python3 -B - "$local_case" <<'PY'
import os
from pathlib import Path
import sys

out = Path(sys.argv[1])
cpus = sorted(os.sched_getaffinity(0))
root = Path("/sys/devices/system/cpu")
physical = {
    tuple((root / f"cpu{cpu}/topology" / name).read_text().strip()
          for name in ("physical_package_id", "core_id"))
    for cpu in cpus
}
if len(cpus) != 4 or len(physical) != 4:
    raise SystemExit(f"Expected four bound physical cores, got {cpus} and {physical}")
with (out / "physical-cores.txt").open("x") as stream:
    for socket, core in sorted(physical):
        print(f"{socket}:{core}", file=stream)
PY
exec "$@"
