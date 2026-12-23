"""Supervise the single integrated fit. Keep sampling outside the CUDA worker."""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess as sp
import sys
import time
import traceback

ROOT = Path("scratch")
N = 50_000_000


def query(*args):
    return sp.check_output(["nvidia-smi", *args], timeout=12, text=True).strip()


def compute():
    return query("--query-compute-apps=pid", "--format=csv,noheader,nounits")


def snapshot():
    raw = query("--query-gpu=uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits")
    cards = {}
    for line in raw.splitlines():
        uuid, used, pct = (s.strip() for s in line.split(","))
        cards[uuid] = [int(used), int(pct)]
    if len(cards) != 8:
        raise RuntimeError("Expected exactly eight GPUs")
    return cards


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*2**20), b""):
            h.update(block)
    return h.hexdigest()


def ram(pid):
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
        return next((int(x.split()[1]) for x in lines if x.startswith("VmRSS:")), 0)
    except (FileNotFoundError, ProcessLookupError):
        return 0


def sample_worker(cards, deadline):
    proc = sp.Popen([sys.executable, "-Bu", "integrated.py"],
                    start_new_session=True)
    records = []
    last = 0
    try:
        with (ROOT / "samples.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["monotonic_s", "worker_kib", "uuid",
                             "used_mib", "util_pct"])
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("Reached internal compute deadline")
                values = snapshot()
                t = time.monotonic()
                if values.keys() != cards.keys():
                    raise RuntimeError("GPU allocation changed")
                rss = ram(proc.pid)
                records.append((t, rss, values))
                writer.writerows((t, rss, card, *values[card]) for card in cards)
                if t - last >= 60:
                    last = t
                    phase = ROOT / "phase.json"
                    status = json.loads(phase.read_text()) if phase.exists() else {}
                    print(json.dumps(dict(stage=status.get("phase", "startup"),
                        worker_kib=rss, gpu_pct=[v[1] for v in values.values()],
                        gpu_mib=[v[0] for v in values.values()])), flush=True)
                    f.flush()
                time.sleep(1)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker exit {proc.returncode}")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
    return records


def summary(samples, cards):
    if not samples:
        raise ValueError("No GPU samples in interval")
    sums = [sum(m for m, u in data.values()) for _, _, data in samples]
    per = [max(d[card][0] for _, _, d in samples) for card in cards]
    active = [sum(d[card][1] > 0 for _, _, d in samples) for card in cards]
    mean = [round(sum(d[card][1] for _, _, d in samples)/len(samples), 2)
            for card in cards]
    return dict(samples=len(samples), peak_ram_gib=max(r for _, r, _ in samples)/2**20,
                peak_concurrent_vram_gib=max(sums)/1024,
                peak_card_vram_gib=max(per)/1024, peak_per_card_mib=per,
                active_samples=active, mean_utilization_pct=mean)


def publish(dest, path):
    other = dest / path.name
    if other.exists():
        raise FileExistsError(other)
    digest_local = digest(path)
    with path.open("rb") as src, other.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8*2**20)
    if other.stat().st_size != path.stat().st_size or digest(other) != digest_local:
        raise RuntimeError(f"Readback failed: {path.name}")
    return digest_local


def main():
    start = time.monotonic()
    deadline = start + int(os.environ["FIT_LIMIT"])
    dest = Path(os.environ["OUTPUT"])
    ROOT.mkdir()
    dest.mkdir(parents=True, exist_ok=False)
    state = dict(accepted=False, bundle=os.environ["BUNDLE_SHA256"],
                 image=os.environ["IMAGE"], cleanup=False)
    try:
        if compute():
            raise RuntimeError("GPU occupied at admission")
        cards = snapshot()
        (ROOT / "topology.txt").write_text(query("topo", "-m") + "\n")
        state.update(gpus=list(cards), baseline=cards)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(cards)
        samples = sample_worker(cards, deadline)
        fit = json.loads((ROOT / "fit.json").read_text())
        a, b, c = (fit[k] for k in ("fit_start", "preprocess_end", "fit_end"))
        state["worker"] = summary(samples, cards)
        state["fit"] = summary([r for r in samples if a <= r[0] <= c], cards)
        state["preparation"] = summary([r for r in samples if a <= r[0] < b], cards)
        state["layout_window"] = summary([r for r in samples if b <= r[0] <= c], cards)
        state.update(total_s=fit["total_s"], callback_epochs=fit["callback_epochs"],
                     quality=fit["quality"], input_sha256=fit["input_sha256"],
                     layout_sha256=fit["layout_sha256"],
                     init_sha256=fit["init_sha256"])
        print("MEASURED", json.dumps(state), flush=True)
        state["sha256"] = {}
        for name in ("fit.json", "samples.csv", "topology.txt",
                     "evaluation-layout.npy", "layout.f32"):
            state["sha256"][name] = publish(dest, ROOT / name)
        if (fit["finite_rows"] != N or fit["callback_epochs"] != 200 or
                min(state["preparation"]["active_samples"]) < 2 or
                state["sha256"]["layout.f32"] != fit["layout_sha256"]):
            raise RuntimeError("Incomplete fit, output or 8-GPU activity evidence")
        state["accepted"] = True
    except BaseException as e:
        state.update(accepted=False, reason=str(e))
        traceback.print_exc()
    finally:
        for i in range(8):
            if not compute():
                state["cleanup"] = True
                break
            time.sleep(1)
        state["accepted"] &= state["cleanup"]
        state["worker_and_audit_s"] = time.monotonic()-start
        (ROOT / "receipt.json").write_text(json.dumps(state, indent=2))
        print("FINAL", json.dumps(state), flush=True)
        publish(dest, ROOT / "receipt.json")
    return 0 if state["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
