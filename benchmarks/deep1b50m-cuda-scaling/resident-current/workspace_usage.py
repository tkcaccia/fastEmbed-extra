"""Audit supplemental disk-space samples without conflating them with disk I/O."""
import json
import math

from inputs import require


def summarize(samples, clocks):
    """Peak allocated blocks in each interval, excluding straddling samples."""
    result = {}
    previous = -math.inf
    for start, stop, temp, work, frozen in samples:
        require(all(type(x) in (float, int) and math.isfinite(x) for x in (start, stop))
                and 0 < start <= stop and previous <= start
                and all(type(x) is int and x >= 0 for x in (temp, work, frozen)),
                "Invalid disk sample")
        previous = stop
        for op, (begin, end) in clocks.items():
            if begin <= start <= stop <= end:
                r = result.setdefault(op, dict(samples=0, peak_temp_bytes=0,
                    peak_staged_input_and_work_bytes=0, peak_temp_and_staged_bytes=0))
                r["samples"] += 1
                for key, value in (("peak_temp_bytes", temp),
                                   ("peak_staged_input_and_work_bytes", work+frozen),
                                   ("peak_temp_and_staged_bytes", temp+work+frozen)):
                    r[key] = max(r[key], value)
    require(set(result) == set(clocks) and all(r["samples"] >= 2 for r in result.values()),
            "Insufficient disk samples inside fit clocks")
    return result


def audit(records, operations):
    path = records/"fit-ssd.jsonl"
    if not path.exists():
        return None
    log = (records/"monitor/worker.log").read_text().splitlines()
    marks = [s.split() for s in log if s.startswith(("BEGIN ", "END "))]
    require([s[:2] for s in marks] == [[tag, op] for op in operations for tag in ("BEGIN", "END")],
            "Disk sampler needs complete stage clocks")
    times = [float(s[2]) for s in marks]
    require(all(0 < a < b < math.inf for a, b in zip(times, times[1:])),
            "Nonmonotonic stage clocks")
    with path.open() as f:
        return summarize((json.loads(s) for s in f),
                         {op:times[2*i:2*i+2] for i, op in enumerate(operations)})
