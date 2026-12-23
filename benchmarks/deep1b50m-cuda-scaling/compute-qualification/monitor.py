"""Sample a single reserved CUDA allocation. Never touch unrelated processes."""
import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import time


def query(kind, fields):
    result = sp.check_output(["nvidia-smi", "--query-" + kind + "=" + fields,
                              "--format=csv,noheader,nounits"], text=True, timeout=6)
    return [row for row in csv.reader(result.splitlines(), skipinitialspace=True) if row]


def contexts():
    return query("compute-apps", "gpu_uuid,pid")


def rss_mib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def summarize(log, samples):
    # Count only samples entirely inside a timed section, excluding audits.
    start, reports = {}, {}
    for line in log.splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[0] not in ("BEGIN", "END"):
            continue
        tag, name, stamp = fields
        if tag == "BEGIN":
            start[name] = float(stamp)
            continue
        rows = [row for row in samples if start[name] <= row[0]
                and row[1] <= float(stamp)]
        report = {"samples": len(rows)}
        if rows:
            mem = [r[2] for r in rows if r[2] is not None]
            report["peak_sampled_RSS_MiB"] = max(mem, default=None)
            report["peak_total_GPU_MiB"] = max(sum(r[4]) for r in rows)
            report["peak_per_GPU_MiB"] = list(map(max, zip(*(r[4] for r in rows))))
            # An NVML sample averages a device-specific interval. Do not
            # infer comparable utilization for subsecond correctness checks.
            if len(rows) >= 4 and float(stamp) - start[name] >= 2:
                report["mean_per_GPU_percent"] = [
                    sum(column) / len(rows) for column in zip(*(r[3] for r in rows))]
        reports[name] = report
    return reports


def run(args):
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    inventory = query("gpu", "uuid,name,driver_version,memory.total")
    ids = [row[0] for row in inventory]
    if len(set(ids)) != args.cards or len(ids) != args.cards or contexts():
        raise RuntimeError("Expected the exact allocation with empty compute contexts")
    (args.out / "devices.json").write_text(json.dumps(inventory))
    logfile = args.out / "worker.log"
    samples = []
    with logfile.open("x") as log, (args.out / "samples.jsonl").open("x") as raw:
        worker = sp.Popen(args.command, stdout=log, stderr=sp.STDOUT,
                          start_new_session=True)
        deadline = time.monotonic() + args.timeout
        offset = 0
        try:
            while worker.poll() is None:
                # Expose only complete stage markers. No data or process arguments.
                with logfile.open("rb") as stream:
                    stream.seek(offset)
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        offset += len(line)
                        if line.startswith((b"BEGIN ", b"END ", b"OK ")):
                            print("STAGE", line[:110].decode("ascii", "replace").strip(),
                                  flush=True)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Worker time limit")
                before = time.time()
                stats = query("gpu", "uuid,utilization.gpu,memory.used")
                if [row[0] for row in stats] != ids:
                    raise RuntimeError("GPU inventory changed")
                row = [before, time.time(), rss_mib(worker.pid),
                       [int(r[1]) for r in stats], [int(r[2]) for r in stats]]
                samples.append(row)
                print(json.dumps(row), file=raw, flush=True)
                time.sleep(0.2)
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                try:
                    worker.wait(timeout=8)
                except sp.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait(timeout=8)
            log.flush()
            for _ in range(5):
                left = contexts()
                if not left:
                    break
                time.sleep(1)
            result = {"exit": worker.returncode, "remaining_contexts": left,
                      "stages": summarize(logfile.read_text(), samples)}
            (args.out / "resource-audit.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
            if left:
                raise RuntimeError("GPU cleanup not verified")
    if worker.returncode or not result["stages"]:
        raise RuntimeError("Missing timings or unsuccessful worker")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cards", required=True, type=int, choices=[1, 2, 4, 8])
    parser.add_argument("--timeout", required=True, type=int, choices=range(1, 7201),
                        metavar="SECONDS")
    parser.add_argument("command", nargs="+")
    run(parser.parse_args())
