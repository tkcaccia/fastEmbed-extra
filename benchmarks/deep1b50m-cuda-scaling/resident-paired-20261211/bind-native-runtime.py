"""Bind unsubmitted native Jobs to the independently verified chunked build."""

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import shlex
import argparse


ROOT = "/runner/figure4-resident-paired-20261211"
PINNED = {
    "publish.py": "2090ad4e8b06b2b9091deb9adf4f7b22550946e7a0ae291bfc7f8b5d136f27ab",
    "materialize.py": "d178e841325c0996753414d54e8dbde9f9c7dc6c49d782ac51ac9effcadf37a9",
}
RUNTIME = re.compile(r"/results/deep1b50m-cuda-scaling/build-(blackwell|h200)-[0-9a-f]{12}")
ORIGINAL = re.compile(r"build-(blackwell|h200)-[0-9a-f]{12}")
CONSUMER = re.compile(r"runtime-recovery-[0-9a-f]{12}/consumer")


def bind(plan_dir, readback, prefix, attempts):
    if not re.fullmatch(r"[0-9a-f]{12}", prefix) or attempts < 1:
        raise ValueError("Use the sealed runtime build prefix and actual retry count")
    for name, expected in PINNED.items():
        if hashlib.sha256((readback / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Runtime consumer differs for {name}")
    consumer = f"runtime-recovery-{prefix}/consumer"
    root = f"{ROOT}/{consumer}"
    seals = "\n".join(f"{digest}  {root}/{name}" for name, digest in PINNED.items())
    for path in sorted(plan_dir.glob("native-*-g[1248].json")):
        if path.with_name(f"{path.stem}-submission.log").exists():
            raise ValueError(f"Cannot modify a submitted specification: {path.name}")
        spec = json.loads(path.read_text())
        shell = spec["command"][2]
        old = RUNTIME.search(shell)
        if old is None:
            raise ValueError(f"Cannot locate original build reference: {path.name}")
        architecture = old[1]
        cuda_arch = "120" if architecture == "blackwell" else "90"
        store = f"/results/deep1b50m-cuda-scaling/build-{architecture}-{prefix}"
        dest = "/tmp/native-runtime-compatible"
        if dest in shell:
            shell = ORIGINAL.sub(f"build-{architecture}-{prefix}", shell)
            spec["command"][2] = CONSUMER.sub(consumer, shell)
            path.write_text(json.dumps(spec, indent=2) + "\n")
            continue
        prepare = (
            f"printf '%s\\n' {shlex.quote(seals)} | sha256sum --strict -c -; "
            f"PYTHONDONTWRITEBYTECODE=1 /opt/conda/bin/python {root}/materialize.py "
            f"{store} {dest} {cuda_arch}"
        )
        before, separator, launch = shell.rpartition("; exec ")
        if not separator or old[0] not in launch:
            raise ValueError("Missing bound replay command")
        spec["command"][2] = f"{before}; {prepare}; exec {launch.replace(old[0], dest)}"
        path.write_text(json.dumps(spec, indent=2) + "\n")
    budget_file = plan_dir / "budget.json"
    budget = json.loads(budget_file.read_text())
    recovery = Decimal("0.366674") * attempts
    previous = Decimal(budget.get("runtime_recovery_ceiling_usd", "0"))
    total = Decimal(budget["total_ceiling_usd"]) - previous + recovery
    if total > Decimal(budget["authorized_credit_usd"]):
        raise ValueError("Validated runtime recovery would exceed the campaign ceiling")
    budget.update(runtime_recovery_ceiling_usd=str(recovery),
                  total_ceiling_usd=str(total),
                  reserved_for_retries_usd=str(Decimal("104") - total))
    budget_file.write_text(json.dumps(budget, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_dir", type=Path)
    parser.add_argument("readback", type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--attempts", required=True, type=int)
    args = parser.parse_args()
    bind(args.plan_dir, args.readback, args.prefix, args.attempts)
