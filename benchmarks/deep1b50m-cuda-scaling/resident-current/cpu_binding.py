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
    # Each GPU row has a name, one connection per GPU, then CPU affinity.
    rows = [s.split() for s in text.splitlines() if re.match(r"^\s*GPU\d+\s", s)]
    local = []
    if len(rows) == cards and all(len(row) > cards+1 for row in rows):
        local = [cpu_set(row[cards+1]) & permitted for row in rows]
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
