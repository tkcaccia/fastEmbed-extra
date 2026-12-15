"""Replay all archived cells before admission to the 26-fit publication panel."""

from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
EXPECTED_CSV = "7e062242a080a4f1b93b8cafa1255593678729c9b8058c3db42f6843497e7557"
EXPECTED_COLLECTION = "5b023dc19136f2333ea24aa70d4e83a438bb9b47c4b13c89d68431aab91718cc"
EXPECTED_REPORT = "adf6bdb647632aff009e0e2256ac8e6f7c09770993bfe0b1e8b053fea42b8a48"


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Archived evidence changed: {path}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--sanitized", action="store_true",
                        help="Omit provider job identifiers from the portable summary")
    args = parser.parse_args()

    rows_path = ROOT / "figure4-resident-rtx.csv"
    check(rows_path, EXPECTED_CSV)
    check(args.receipts / "collection.json", EXPECTED_COLLECTION)
    check(args.report, EXPECTED_REPORT)
    report = runpy.run_path(str(args.report))
    rows = list(report["rows"](args.receipts))
    rebuilt = io.StringIO(newline="")
    writer = csv.DictWriter(rebuilt, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    if rebuilt.getvalue().encode() != rows_path.read_bytes():
        raise ValueError("The validated receipt replay differs from the frozen published ledger")

    renderer = runpy.run_path(str(ROOT / "render-main-results.py"))
    eligible = renderer["complete_gpu_fits"](renderer["read_csv"](rows_path))
    selected = {(r["implementation"], r["operation"], int(r["allocation"])): r
                for r in eligible}
    for arm, method, count in selected:
        run = args.receipts / f"{arm}-rtx-pro-6000-g{count}"
        provider = json.loads((run / "provider.json").read_text())
        if provider["provider_stage"] != "COMPLETED" or not provider["report_eligible"]:
            raise ValueError(f"Ineligible allocation: {run}")
        if provider["job_id"] != selected[arm, method, count]["job_id"]:
            raise ValueError(f"Provider ID differs: {run}")
    ratios = {}
    for name in ("pca", "tsne"):
        start = float(selected["native", name, 2]["time_s"])
        end = float(selected["native", name, 8]["time_s"])
        ratios[name] = {"device_counts": [2, 8], "elapsed_s": [start, end],
                        "elapsed_ratio": start / end}
    partial = [r for r in rows if r["terminal_evidence"] == "worker_audited_partial_allocation"]
    summary = {"all_rows_replayed_exactly": len(rows),
               "published_fits": dict(Counter(r["implementation"] for r in eligible)),
               "ratios": ratios,
               "worker_only_exclusions": [{"operation": r["operation"], "time_s": r["time_s"],
                                           "job_id": r["job_id"]} for r in partial],
               "cuML_tsne_one_gpu": selected.get(("nvidia", "tsne", 1)) or "cuda_capacity",
               "frozen_csv_sha256": EXPECTED_CSV}
    if args.sanitized:
        for item in summary["worker_only_exclusions"]:
            del item["job_id"]
        summary.update(collection_sha256=EXPECTED_COLLECTION, report_sha256=EXPECTED_REPORT)
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
