"""Freeze the planned Figure 4 Jobs matrix with an aggregate spending ceiling."""

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import shlex


CAMPAIGN = "figure4-resident-paired-20261211"
IMAGES = {
    "native": "docker.io/rapidsai/base@sha256:"
              "dd61559021e5e843c421c787aefdeaca130c1e815d4a9b2267b61e3705e47707",
    "nvidia": "docker.io/rapidsai/base@sha256:"
              "4e22c5f87283ebe51d7e52e9a26931ee1d8b7d2e14cb5b8f2ff544b5d558a422",
}
WINDOWS = {
    "native": {1: 70, 2: 63, 4: 58, 8: 54},
    "nvidia": {1: 75, 2: 65, 4: 60, 8: 56},
}
MINUTE_USD = {
    "rtx-pro-6000": Decimal("0.045833"),
    "rtx-pro-6000x2": Decimal("0.091667"),
    "rtx-pro-6000x4": Decimal("0.183333"),
    "rtx-pro-6000x8": Decimal("0.366667"),
}


def rows():
    for arm, windows in WINDOWS.items():
        methods = ["knn", "pca", "umap"]
        if arm == "native":
            methods = methods + ["tsne"]
        for count, minutes in windows.items():
            yield arm, "rtx-pro-6000", count, minutes, methods


def spec_for(row, archive, sha, source_prefix, volumes):
    arm, hardware, count, minutes, methods = row
    flavor = hardware if count == 1 else f"{hardware}x{count}"
    case = f"{arm}-{hardware}-g{count}"
    image = IMAGES[arm]
    runtime = f"/results/deep1b50m-cuda-scaling/build-blackwell-{source_prefix}"
    out = f"/results/{CAMPAIGN}/{sha[:12]}/{case}"
    archive = f"/runner/{CAMPAIGN}/{archive}"
    launch = ["/bin/bash", "/tmp/fer-worker/launch.sh", "/tmp/fer-worker",
              arm, runtime if arm == "native" else "-", out,
              str(minutes * 60 - 480), image, "--gpu-count", str(count),
              "--hardware", hardware, "--methods", *methods]
    command = (
        "set -euo pipefail; "
        f"printf '%s\\n' {shlex.quote(sha + '  ' + archive)} | sha256sum --strict -c -; "
        f"mkdir /tmp/fer-worker; tar -xf {shlex.quote(archive)} -C /tmp/fer-worker; "
        "exec " + shlex.join(launch)
    )
    spec = dict(image=image, flavor=flavor, timeout_minutes=minutes,
                namespace="tkcaccia", volumes=volumes, command=["bash", "-lc", command],
                labels={"name": f"fer-figure4-resident-{case}-{sha[:8]}",
                        "campaign": "figure4-resident-20261211", "arm": arm,
                        "gpu-count": str(count), "hardware": hardware})
    return case, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    build = json.loads((args.outdir / "cpu-build.json").read_text())
    source_prefix = (args.outdir / "build-id.txt").read_text().strip().split("-")[-1]
    sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    plan_dir = args.outdir / f"jobs-{sha[:12]}"
    plan_dir.mkdir()
    allocations = []
    for row in rows():
        case, spec = spec_for(row, args.archive.name, sha, source_prefix, build["volumes"])
        cap = (spec["timeout_minutes"] + 2) * MINUTE_USD[spec["flavor"]]
        (plan_dir / f"{case}.json").write_text(json.dumps(spec, indent=2) + "\n")
        allocations.append(dict(case=case, flavor=spec["flavor"],
                                minutes=spec["timeout_minutes"], methods=row[-1],
                                planned_ceiling_usd=str(cap)))
    total = sum(Decimal(x["planned_ceiling_usd"]) for x in allocations) + Decimal("1.90")
    if total > Decimal("104"):
        raise ValueError("Campaign exceeds its US$104 ceiling")
    result = dict(authorized_credit_usd="104", planned_build_ceiling_usd="1.90",
                  total_ceiling_usd=str(total), reserved_for_retries_usd=str(104 - total),
                  archive=args.archive.name, archive_sha256=sha, allocations=allocations)
    (plan_dir / "budget.json").write_text(json.dumps(result, indent=2) + "\n")
    print(plan_dir)
    print(f"Planned ceiling US${total:.2f}; unassigned US${104-total:.2f}")


if __name__ == "__main__":
    main()
