"""Choose physical CPU cores close to the allocated GPUs where permitted."""
import json
import os
from pathlib import Path
import re
import sys


def cpu_set(value):
    if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", value):
        return set()
    result = set()
    for part in value.split(","):
        lo, hi = int(part.split("-")[0]), int(part.split("-")[-1])
        if hi < lo or hi >= 1_048_576:
            return set()
        result.update(range(lo, hi+1))
    return result


def choose(text, cards, permitted, siblings, count=8):
    if type(cards) is not int or cards < 1:
        raise ValueError("Expected a positive GPU count")
    # An unformatted column header starts with GPU0 just like a data row.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", text).split("Legend:", 1)[0]
    lines = [line.split() for line in plain.splitlines() if line.strip()]
    tags = ["GPU" + str(i) for i in range(cards)]
    affinity_column = cards + 1
    if lines and lines[0][:cards] == tags and "CPU" in lines[0]:
        header = lines.pop(0)
        # On some hosts there are also network devices in the matrix.
        cpu = header.index("CPU")
        if header[cpu:cpu + 2] != ["CPU", "Affinity"]:
            raise ValueError("Malformed CPU affinity header")
        affinity_column = cpu + 1
    rows = [row for row in lines if re.fullmatch(r"GPU[0-9]+", row[0])]
    if [row[0] for row in rows] != tags:
        raise ValueError("Missing or out-of-order GPU rows")
    local = []
    for rank, row in enumerate(rows):
        if (len(row) <= affinity_column or row[rank + 1] != "X"
                or row[1:cards + 1].count("X") != 1):
            raise ValueError("Invalid GPU topology row")
        mask = cpu_set(row[affinity_column])
        if not mask and row[affinity_column] != "N/A":
            raise ValueError("Invalid CPU affinity mask")
        local.append(mask & permitted)
    # A whole node can be unavailable inside a job's effective CPU mask.
    # Take cores across the accessible GPU domains in turn, then fill any
    # shortfall using the remaining distinct cores inside the allocation.
    domains = [sorted(s) for s in local if s]
    used, chosen = set(), []
    while len(chosen) < count:
        before = len(chosen)
        for domain in domains or [sorted(permitted)]:
            cpu = next((c for c in domain if siblings[c] not in used), None)
            if cpu is not None:
                chosen.append(cpu)
                used.add(siblings[cpu])
            if len(chosen) == count:
                break
        if len(chosen) == before:
            if not domains:
                raise RuntimeError("Fewer than eight physical cores available")
            domains = []
    return dict(cpus=sorted(chosen), permitted_count=len(permitted),
                chosen_local_per_gpu=[len(set(chosen) & s) for s in local])


if __name__ == "__main__":
    permitted = set(os.sched_getaffinity(0))
    root = Path("/sys/devices/system/cpu")
    siblings = {cpu: (root / f"cpu{cpu}/topology/thread_siblings_list")
                .read_text().strip() for cpu in permitted}
    record = choose(Path("records/topology.txt").read_text(), int(sys.argv[1]),
                    permitted, siblings)
    with open("records/cpu-binding.json", "x") as f:
        json.dump(record, f)
    print(",".join(map(str, record["cpus"])))
