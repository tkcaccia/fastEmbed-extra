"""Seal and review one Figure 6 addendum. No paid action without --submit."""
import argparse
import base64
from decimal import Decimal
from hashlib import sha256
import io
import json
from pathlib import Path
import shlex
import tarfile
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "resident-paired-20261211"
SHARED = OLD / "runner-source/shared"
SPEC = OLD / "jobs-1e60f79ebe4c/nvidia-rtx-pro-6000-g8.json"
IMAGE = ("docker.io/rapidsai/base@sha256:"
         "4e22c5f87283ebe51d7e52e9a26931ee1d8b7d2e14cb5b8f2ff544b5d558a422")
REPO = "6fbdaab6a42f04967f962b3e7d90a069c49e644b"
NAME = "fer-f6-knn-umap-integrated-8x-20261222-a1"
FLAVOR = "rtx-pro-6000x8"
LOCK = {
    "input-receipt.json": "506b0f59e0c7bf8779ef93c42addfc00dbb70dc8687e2a3ee62f1964e9a14bc7",
    "score.py": "a7728e618af983704f673127da0581031ee37257701ba195a928a7521f489896",
    "nvidia/worker.py": "2e4d03745adb6c831ee9539d2999533b6fd5b353785043ac34a7298d44a79ad7",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def seal():
    buf = io.BytesIO()
    hashes = {}
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for member in [*LOCK, "integrated.py", "monitor.py"]:
            path = (SHARED if member in LOCK else HERE) / member
            data = path.read_bytes()
            if member.endswith(".py"):
                compile(data, path.name, "exec")
            digest = sha256(data).hexdigest()
            if member in LOCK:
                require(digest == LOCK[member], "Changed Figure 6 asset")
            hashes[path.name] = digest
            item = tarfile.TarInfo(path.name)
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
    return buf.getvalue(), hashes


def recipe(minutes):
    import gzip
    archive, hashes = seal()
    digest = sha256(archive).hexdigest()
    spec = json.loads(SPEC.read_text())
    require(spec["image"] == IMAGE and spec["flavor"] == FLAVOR and
            spec["namespace"] == "tkcaccia", "Different historical hardware")
    volumes = [v for v in spec["volumes"] if v["mount_path"] != "/runner"]
    require([(v["mount_path"], v["type"], v["read_only"]) for v in volumes]
            == [("/data", "bucket", True), ("/results", "bucket", False)],
            "Unexpected mounts")
    payload = base64.b64encode(gzip.compress(archive, mtime=0)).decode("ascii")
    shell = ("set -euo pipefail; umask 077; dir=$(mktemp -d); cd \"$dir\"; "
             f"printf %s {shlex.quote(payload)} | base64 -d | gzip -dc > run.tar; "
             f"echo '{digest}  run.tar' | sha256sum -c -; tar -xf run.tar; "
             "exec /opt/conda/bin/python -Bu monitor.py")
    require(len(shell) < 115000, "Command too long")
    prefix = NAME + "-" + digest[:12]
    env = dict(OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BUNDLE_SHA256=digest, IMAGE=IMAGE, OUTPUT="/results/" + prefix,
               FIT_LIMIT=str(60*(minutes-3)))
    return dict(archive_sha256=digest, files=hashes, reference_commit=REPO,
                command=["bash", "-lc", shell], image=IMAGE, flavor=FLAVOR,
                volumes=volumes, output_prefix=prefix, env=env, minutes=minutes,
                labels={"campaign":NAME, "runner":digest[:16], "gpu-count":"8"})


def review(spec, api, token, cap):
    require(api.whoami()["name"] == "tkcaccia", "Incorrect Jobs account")
    jobs = list(api.list_jobs(namespace="tkcaccia", timeout=20))
    require(not any((job.labels or {}).get("campaign")==NAME for job in jobs),
            "Prior allocation exists. No automatic retries.")
    require(not any(job.status.stage in ("SCHEDULING", "RUNNING", "PENDING")
                    for job in jobs), "Another job is active")
    hw, = [r for r in api.list_jobs_hardware() if r.name == FLAVOR]
    require(str(hw.accelerator.quantity) == "8" and
            hw.accelerator.model == "RTX PRO 6000" and hw.unit_label == "minute"
            and 0 < hw.unit_cost_micro_usd <= 366667, "Hardware or price changed")
    guard = Decimal((hw.unit_cost_micro_usd+1)*(spec["minutes"]+2))/10**6
    request = Request("https://huggingface.co/api/settings/billing/credits",
                      headers={"Authorization":"Bearer "+token})
    with urlopen(request, timeout=15) as response:
        credits = json.load(response)
    balance = Decimal(str(credits["balanceUsd"]))
    require(credits["billingMode"] == "prepaid" and balance.is_finite()
            and balance >= guard and cap.is_finite() and cap >= guard,
            "Insufficient prepaid credit or spending authorization")
    source, dest = [v["source"] for v in spec["volumes"]]
    require(all(api.bucket_info(b).private for b in (source, dest)),
            "Both storage buckets must be private")
    item, = api.get_bucket_paths_info(source, paths=["base.mod10.100000000.fbin"])
    require(item.size == 38400000008, "Wrong input size")
    require(not list(api.get_bucket_paths_info(
        dest, paths=[spec["output_prefix"]+"/"+p for p in
                     ("receipt.json", "fit.json", "layout.f32")])),
        "Output prefix already populated")
    return dict(guard_usd=str(guard), cap_usd=str(cap),
                rate_micro_usd=hw.unit_cost_micro_usd, prepaid=str(balance))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--minutes", type=int, choices=(35, 45), required=True)
    p.add_argument("--max-usd", type=Decimal, required=True)
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    from huggingface_hub import HfApi, Volume, get_token
    api = HfApi()
    spec = recipe(args.minutes)
    billing = review(spec, api, get_token(), args.max_usd)
    args.out.mkdir(exist_ok=True, parents=True)
    reviewed = args.out / "review.json"
    saved = {k:v for k,v in spec.items() if k != "command"}
    saved["command_sha256"] = sha256(spec["command"][2].encode()).hexdigest()
    saved["max_usd"] = str(args.max_usd)
    print(json.dumps(dict(sha256=spec["archive_sha256"], minutes=args.minutes,
                          **billing, submit=args.submit)), flush=True)
    if not args.submit:
        reviewed.write_text(json.dumps(saved, indent=2))
        return
    require(json.loads(reviewed.read_text()) == saved, "Missing or changed review")
    with (args.out / "submission.lock").open("x") as lock:
        lock.write(spec["archive_sha256"] + "\n")
    job = api.run_job(image=spec["image"], command=spec["command"], env=spec["env"],
                      labels=spec["labels"], flavor=FLAVOR, timeout=60*args.minutes,
                      volumes=[Volume(**v) for v in spec["volumes"]],
                      namespace="tkcaccia")
    result = dict(id=job.id, stage=job.status.stage, flavor=job.flavor,
                  created_at=job.created_at.isoformat(), budget=billing,
                  bundle=spec["archive_sha256"], output=spec["output_prefix"])
    (args.out / "job.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
