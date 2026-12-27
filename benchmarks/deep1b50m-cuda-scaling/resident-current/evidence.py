"""Distill verified Figure 6 receipts for publication without data or credentials.

Run after the source-checked importers. Preserve the original, private job
records independently. This script never opens an array or invokes a job.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import import_rapids
import workspace_usage
import import_receipts as native
from inputs import require, save


def compact(directory, arm):
    rec = directory / "records"
    job = native.load(directory / "job-status.json")
    fit = rec / "fit"
    execution = native.load(fit / "execution.json")
    timing = native.load(rec / "monitor" / "resource-audit.json")["stages"]
    out = dict(job=job, input_sha256=native.audit.PREFIX, rows=native.N, k=native.K,
               seed=42, storage="resident", status=native.load(fit/"complete.json"),
               sampled_resources=timing, recall=native.load(rec/"recall.json"))
    if arm == "native":
        out.update(sources=native.load(rec/"sources.json"), cpu_workers=execution["cpu_workers"],
                   cards=len(native.vector(execution["devices"])))
        disk = workspace_usage.audit(rec, native.START)
        if disk is not None:
            out["sampled_workspace"] = disk
        if (fit/"embedding-graph.json").is_file():
            out["embedding_graph"] = native.load(fit/"embedding-graph.json")
            if out["embedding_graph"]["mode"] == "frozen":
                out["embedding_graph_recall"] = native.load(rec/"frozen-recall.json")
                audit = out["embedding_graph"]["audit"]
                audit.pop("query_rows")
    else:
        out.update(versions=execution["versions"], cards=1,
                   cpu_workers=len(execution["cpu_affinity"]))
    if (directory/"sha256").is_file():
        out["receipt_archive_sha256"] = (directory/"sha256").read_text().split()[0]
    out["methods"] = methods = {}
    for name in ("knn", "tsne", "umap"):
        raw = (fit/(name+".json")).read_bytes()
        r = json.loads(raw)
        public = {k:r[k] for k in ("seconds","stages","controls","timing_scope",
                                     "requested_epochs","reported_iteration",
                                     "status","error_type","knn_included") if k in r}
        if r.get("status")=="failed":
            public["attempt_seconds"]=r["attempt_seconds"]
            public["outcome"]=("cuda_capacity" if name=="tsne" else "nonfinite_layout")
        if arm == "native":
            public["process_io"] = native.storage_bytes(r.get("storage_io"))
            public["devices"] = native.card_details(rec, name, r["config"])
        public["receipt_sha256"] = sha256(raw).hexdigest()
        if "config" in r:
            config = r["config"]
            fields = ("backend","actual_backend","knn_provider","distribution",
                      "knn_selection","device_bytes_estimate","device_free_bytes_at_build",
                      "host_workspace_required_bytes","target_recall",
                      "device_reference_rows","per_device_work","index_build_count",
                      "replication_bytes","index_build_seconds","search_seconds",
                      "build_seconds","search_timing","build_timing","distribution_plan",
                      "source_read_and_upload_seconds","index_replication_seconds",
                      "query_search_and_merge_seconds","query_merge_overlap_enabled",
                      "cuda_stage_seconds","per_device_repulsion_rows","fft_elapsed_sec",
                      "affinity_elapsed_sec","graph_assembly_seconds","nn_descent_niter","cagra_settings",
                      "timing_scope","nn_engine","init","init_backend","optimizer",
                      "initialization_elapsed_sec","optimization_elapsed_sec",
                      "early_exaggeration_iter_actual","n_iter_actual","max_iter_actual",
                      "n_epochs","min_dist","spectral_n_iter","graph_nnz",
                      "probabilities","fft_ownership","per_device_attraction_edges",
                      "synchronization_seconds","device_phase_seconds","graph_component_count",
                      "graph_largest_component_fraction","graph_cache","neighbor_repair",
                      "per_device_edge_visits","gpu_devices","perplexity","learning_rate")
            public["config"] = {k:config[k] for k in fields if k in config}
            if name == "umap":
                g = config["graph_build"]
                public["graph_build"] = {k:g[k] for k in ("routing", "seconds",
                    "device_edges", "membership_rows_solved", "membership_parameters_reused",
                    "cross_owner_records_via_host","cross_owner_records_via_cuda") if k in g}
            if "repair" in r:
                public["repair"] = r["repair"]
        if name != "knn" and (rec/(name+"-quality.json")).exists():
            public["quality"] = native.load(rec/(name+"-quality.json"))
            # The importer has recomputed the overlap from the private lists.
            # Retain the counts and a commitment to the lists, not the lists.
            full = public["quality"].get("full_layout")
            if full:
                for key in ("queries", "neighbors"):
                    encoded = json.dumps(full.pop(key), separators=(",", ":")).encode()
                    full[key + "_json_sha256"] = sha256(encoded).hexdigest()
        methods[name] = public
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-sha256",required=True)
    p.add_argument("--run-date",required=True)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--rapids",required=True,type=Path)
    p.add_argument("--pair",action="store_true",help="Require only 1 and 2 GPUs")
    p.add_argument("native",type=Path,nargs="+")
    args = p.parse_args()
    allocations = import_rapids.CARDS[:2] if args.pair else import_rapids.CARDS
    require(len(args.native) == len(allocations), "Wrong number of native receipts")
    rows = native.collect(args.native,args.source_sha256,args.run_date)
    require({int(r["allocation"]) for r in rows} == set(allocations) and
            len(rows) == len(allocations) * len(native.START), "Wrong native allocation set")
    entries = [compact(folder, "native") for folder in args.native]
    require(len({"sampled_workspace" in entry for entry in entries}) == 1,
            "Inconsistent disk monitoring across native allocations")
    out = args.output
    out.mkdir(exist_ok=False)
    def emit(name, data):
        with (out/name).open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=native.FIELDS,lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    emit("native.csv",rows)
    combined=import_rapids.combine(out/"native.csv",args.rapids,pair=args.pair)
    require(len(combined)==2*len(rows), "Incomplete combined ledger")
    emit("figure6.csv",combined)
    for entry in entries:
        save(out/("native-g%d.json"%entry["cards"]),entry)
    save(out/"rapids-g1.json",compact(args.rapids,"rapids"))
    with (out/"SHA256SUMS").open("x") as f:
        for path in sorted(out.iterdir()):
            if path.name!="SHA256SUMS":
                f.write(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n")


if __name__ == "__main__":
    main()
