"""Audit an integrated 50M receipt and compare it to the Figure 6 stage sums."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from launch import OLD, IMAGE, require, seal
from monitor import digest, summary

LEDGER = OLD / "figure4-resident-rtx.csv"


def reference():
    require(hashlib.sha256(LEDGER.read_bytes()).hexdigest() ==
            "7e062242a080a4f1b93b8cafa1255593678729c9b8058c3db42f6843497e7557",
            "Changed original measurements")
    with LEDGER.open() as f:
        data = list(csv.DictReader(f))
    for name in ("native", "nvidia"):
        rows = {r["operation"]: r for r in data
                if r["implementation"] == name and r["allocation"] == "8"
                and r["operation"] in ("knn", "umap") and r["status"] == "pass"}
        require(set(rows) == {"knn", "umap"}, "Incomplete Figure 6 measurements")
        k, u = rows["knn"], rows["umap"]
        require(k["actual_gpus"] == "8" and
                u["actual_gpus"] == ("8" if name == "native" else "1"),
                "Unexpected Figure 6 execution")
        yield dict(implementation=name, knn_s=float(k["time_s"]),
                   umap_s=float(u["time_s"]),
                   stage_sum_s=float(k["time_s"])+float(u["time_s"]),
                   peak_ram_gib=max(float(r["peak_ram_gib"]) for r in (k,u)),
                   peak_total_vram_gib=max(float(r["peak_total_vram_gib"])
                                           for r in (k,u)),
                   peak_card_vram_gib=max(float(r["peak_card_vram_gib"])
                                          for r in (k,u)),
                   trustworthiness=u["trustworthiness"] or None,
                   preservation=u["preserve_at_30"] or None)


def audit(path):
    r = json.loads((path / "receipt.json").read_text())
    f = json.loads((path / "fit.json").read_text())
    require(r["accepted"] and r["cleanup"] and r["image"] == IMAGE and
            r["bundle"] == hashlib.sha256(seal()[0]).hexdigest(),
            "Unverified job or changed runner")
    for item in ("fit.json", "layout.f32", "samples.csv",
                 "evaluation-layout.npy", "topology.txt"):
        require(digest(path / item) == r["sha256"][item], f"Changed output {item}")
    base = OLD/"verified-receipts/nvidia-rtx-pro-6000-g8/full"
    old = json.loads((base/"nvidia-umap/result.json").read_text())
    for k in ("input_sha256", "init_sha256", "epochs", "controls", "versions"):
        require(f[k] == old[k], f"Unmatched {k}")
    require(f["rows"] == f["finite_rows"] == 50000000 and
            f["callback_epochs"] == 200 and f["device_ids"] == "all" and
            f["build_algo"] == "nn_descent" and len(f["devices"]) == 8 and
            f["layout_sha256"] == r["sha256"]["layout.f32"] and
            (path/"layout.f32").stat().st_size == 400000000,
            "Wrong coordinates, GPU request or optimizer schedule")
    require(f["quality"]["evaluated_rows"] == 2000 and f["quality"]["k"] == 30,
            "Mismatched evaluation scope")
    grouped = {}
    with (path/"samples.csv").open() as stream:
        for row in csv.DictReader(stream):
            t = float(row["monotonic_s"])
            ram, devices = grouped.setdefault(t, (int(row["worker_kib"]), {}))
            require(row["uuid"] not in devices, "Duplicate GPU sample")
            devices[row["uuid"]] = [int(row["used_mib"]), int(row["util_pct"])]
    require(all(set(d)==set(r["gpus"]) for ram,d in grouped.values()),
            "Incomplete telemetry")
    a,b,c = f["fit_start"], f["preprocess_end"], f["fit_end"]
    for name, lo, hi in (("worker",0,float("inf")), ("fit",a,c),
                         ("preparation",a,b), ("layout_window",b,c)):
        records = [(t,*v) for t,v in grouped.items() if lo<=t<hi]
        require(summary(records, r["gpus"])==r[name], "Bad resource summary")
    require(min(r["preparation"]["active_samples"]) >= 2,
            "Eight-GPU participation not established")
    require(abs((c-a)-f["total_s"])<1e-6 and r["total_s"]==f["total_s"],
            "Inconsistent total timer")
    return dict(integrated_s=f["total_s"], quality=f["quality"],
                preparation_active=r["preparation"]["active_samples"],
                layout_active=r["layout_window"]["active_samples"],
                peak_ram_gib=r["worker"]["peak_ram_gib"],
                peak_total_vram_gib=r["worker"]["peak_concurrent_vram_gib"],
                peak_card_vram_gib=r["worker"]["peak_card_vram_gib"])


if __name__ == "__main__":
    prior = list(reference())
    result = dict(historical_stage_sums=prior)
    if sys.argv[1:]:
        new = audit(Path(sys.argv[1]))
        result["integrated"] = new
        result["stage_sum_over_integrated"] = {
            p["implementation"]:p["stage_sum_s"]/new["integrated_s"] for p in prior}
    print(json.dumps(result, indent=2))
