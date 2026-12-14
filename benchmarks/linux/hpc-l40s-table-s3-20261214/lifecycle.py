"""Bounded process-group helpers from the resident Slurm GPU lifecycle runner."""

import json
import os
from pathlib import Path
import signal
import subprocess
import time


def log(event, **fields):
    print(json.dumps(dict(event=event, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',
          time.gmtime()), **fields), sort_keys=True), flush=True)


def checked_command(args, seconds=5):
    return subprocess.run(args, check=True, capture_output=True, text=True,
                          timeout=seconds).stdout


def group_pids(pgid):
    found = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            if stat[0] != 'Z' and int(stat[2]) == pgid:
                found.add(int(proc.name))
        except (OSError, IndexError, ValueError):
            continue
    return found


def stop_group(pgid):
    for sig, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        members = group_pids(pgid)
        if not members:
            return
        log('shutdown', signal=sig.name, pids=sorted(members))
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not group_pids(pgid):
                return
            time.sleep(0.5)
