"""Check the standard GPU monitor and Planner receipts after the R process exits."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_input(path, n):
    digests = {
        131075: "5ae5184bca64946005459287ae83b9c113cdd9b155524ff988da71e3b1103644",
        1000000: "ae1fcd3870e3bd244f6cc4c3d0a0ec5bbedaac76e1ad2bd1d52c2ed73a0442e6",
    }
    count = n * 96 * 4
    digest = hashlib.sha256()
    with path.open("rb") as src:
        rows, width = struct.unpack("<ii", src.read(8))
        require(rows >= n and width == 96, "Unexpected fbin header")
        while count:
            block = src.read(min(count, 4 * 1024**2))
            require(block, "Short fbin payload")
            digest.update(block)
            count -= len(block)
    require(digest.hexdigest() == digests[n], "Unexpected Deep1B prefix")


def audit(metrics, monitor, n):
    def read(root, name):
        return json.loads((root / (name + ".json")).read_text())

    inputs = read(metrics, "input")
    require(inputs["n"] == n and inputs["features"] == 96 and
            inputs["neighbors"] == 30 and inputs["gpus"] == 4 and
            inputs["queries_per_split"] == 128 and inputs["query_seed"] == 4771,
            "Input or exact-reference settings changed")
    profile = read(metrics, "planner-input")
    q = profile["query_ids"]
    require(len(q) == len(set(q)) == 256 and min(q) >= 1 and max(q) <= n and
            profile["target"] == 0.99 and profile["width"] == 4 and
            profile["queue"] == 384 and profile["nn_descent_niter"] == 20 and
            profile["cards"] == list(range(4)), "Wrong qualification settings")
    plan = read(metrics, "planner-complete")
    modes = {"sharded", "replicated", "auto", "hybrid"}
    repeats = plan["runs_per_mode"]
    require(repeats in range(1, 5) and profile["repeats"] == repeats,
            "Unmatched repeats")
    expected = {f"planner-{mode}-4-r{r}": mode for mode in modes
                for r in range(1, repeats + 1)}
    require(set(plan["fits"]) == set(expected) and plan["recall_above_target"] and
            not list(metrics.glob("planner-failure-*.json")), "Incomplete qualification")
    devices = read(monitor, "devices")
    require(len(devices) == 4 and len({row[0] for row in devices}) == 4 and
            all("RTX PRO 6000" in row[1].upper() for row in devices),
            "Require four distinct RTX PRO 6000 devices")
    log = read(monitor, "resource-audit")
    require(log["exit"] == 0 and log["remaining_contexts"] == [],
            "Failed worker or remaining CUDA contexts")
    result = []
    for label, requested in sorted(expected.items()):
        f = read(metrics, label)
        t = log["stages"][label]
        summary = plan["fits"][label]
        require(f["case"] == label and f["request"] == requested and
                f["devices"] == list(range(4)) and f["distribution"] ==
                f["distribution_plan"]["selected"] == summary["selected"] and
                f["distribution_plan"]["requested"] == requested and
                f["distribution"] in modes - {"auto"} and
                (requested == "auto" or requested == f["distribution"]) and
                f["seconds"] == summary["seconds"] > 0 and
                math.isfinite(f["seconds"]), f"Invalid fit for {label}")
        require(all(0.99 < f["recall"][s] == summary[s] <= 1
                    for s in ("screen", "holdout")) and f["recall_above_target"],
                f"Low recall for {label}")
        require(t["samples"] > 0 and t["peak_sampled_RSS_MiB"] > 0 and
                len(t["peak_per_GPU_MiB"]) == 4 and
                min(t["peak_per_GPU_MiB"]) > 0 and
                max(t["peak_per_GPU_MiB"]) <= t["peak_total_GPU_MiB"] <=
                sum(t["peak_per_GPU_MiB"]), f"Invalid resource series for {label}")
        activity = t.get("mean_per_GPU_percent")
        if activity is not None:
            require(len(activity) == 4 and all(0 <= a <= 100 for a in activity),
                    f"Invalid utilization for {label}")
        result.append({"case": label, **summary, "resource_samples": t["samples"],
                       "peak_process_MiB": t["peak_sampled_RSS_MiB"],
                       "peak_device_MiB": t["peak_per_GPU_MiB"],
                       "peak_total_GPU_MiB": t["peak_total_GPU_MiB"],
                       "mean_activity_percent": activity})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--rows", type=int, default=1000000, choices=[131075, 1000000])
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--monitor", type=Path)
    args = parser.parse_args()
    verify_input(args.input, args.rows)
    if args.metrics is None and args.monitor is None:
        print("Verified the fixed stride-10 Deep1B prefix.")
    elif args.metrics is None or args.monitor is None:
        parser.error("Use --metrics and --monitor together.")
    else:
        print(json.dumps(audit(args.metrics, args.monitor, args.rows), indent=2))
