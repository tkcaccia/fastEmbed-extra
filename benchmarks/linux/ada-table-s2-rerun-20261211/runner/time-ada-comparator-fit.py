"""Enforce the fit clock separately from the comparator's setup and audit."""

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time


def terminate(process):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    return process.wait(timeout=5)


def measured_fit(started, finished):
    if not finished.is_file():
        return None
    seconds = float(finished.read_text())
    if not started.is_file() or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid comparator fit markers")
    return seconds


def run(root, fit_seconds, overhead_seconds, command):
    started, finished = root / "fit.started", root / "fit.finished"
    receipt = root / "fit-budget.json"
    if any(path.exists() or path.is_symlink() for path in (started, finished, receipt)):
        raise ValueError("Use a fresh comparator attempt directory")
    phase = "setup"
    deadline = time.monotonic() + overhead_seconds
    observed = None
    process = subprocess.Popen(command, start_new_session=True)
    try:
        while process.poll() is None:
            now = time.monotonic()
            if finished.is_file() and phase != "audit":
                observed = measured_fit(started, finished)
                if observed > fit_seconds:
                    code, status, exit_status = terminate(process), "fit_budget_exceeded", 124
                    break
                phase, deadline = "audit", now + overhead_seconds
            elif started.is_file() and phase == "setup":
                phase, deadline = "fit", now + fit_seconds
            if now >= deadline:
                code = terminate(process)
                status = {"setup": "setup_timeout", "fit": "fit_timeout",
                          "audit": "audit_timeout"}[phase]
                exit_status = 124 if phase == "fit" else 125
                break
            time.sleep(0.25)
        else:
            code = process.returncode
            observed = measured_fit(started, finished)
            if observed is not None and observed > fit_seconds:
                status, exit_status = "fit_budget_exceeded", 124
            elif code == 0 and observed is not None:
                status, exit_status = "finished", 0
            else:
                status = "failed"
                exit_status = 125 if code in (0, 124) else code if code > 0 else 128 - code
    except BaseException:
        terminate(process)
        raise
    pending = receipt.with_suffix(".json.part")
    pending.write_text(json.dumps(dict(status=status, fit_limit_seconds=fit_seconds,
                    setup_and_audit_limit_seconds=overhead_seconds, worker_exit_code=code,
                    measured_fit_seconds=observed)) + "\n")
    pending.replace(receipt)
    return exit_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("fit_seconds", type=int)
    parser.add_argument("overhead_seconds", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if min(args.fit_seconds, args.overhead_seconds) < 1 or not args.command:
        parser.error("Positive phase budgets and a comparator command are required")
    raise SystemExit(run(args.output, args.fit_seconds, args.overhead_seconds, args.command))


if __name__ == "__main__":
    main()
