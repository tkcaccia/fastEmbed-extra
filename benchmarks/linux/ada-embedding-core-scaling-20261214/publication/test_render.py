"""Whole-cohort synthetic terminal and provisional publication checks."""

from contextlib import contextmanager
import csv
from itertools import product
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import render as r

CAMPAIGN = r.SWEEP


def write_json(file, obj):
    file.write_text(json.dumps(obj) + "\n")


def seal(folder, records):
    return "".join(f"{r.digest(folder/path)}  {path}\n" for path in records)


def fixture(base):
    controls = base / "controls"
    run = base / "run"
    controls.mkdir()
    run.mkdir()
    lock = "".join(f"{name}\t{value}\n" for name,value in r.SOURCE.items())
    (run/"source-lock.tsv").write_text(lock)
    (run/"runtime-binding.tsv").write_text("1"*64+"\ttest-overlay-inode\n")
    (controls/"source-lock.tsv").write_text(lock)
    (controls/"terminal.tsv").write_text("1758350\tverified\t0\n")
    shutil.copyfile(CAMPAIGN/"cases.tsv",controls/"cases.tsv")
    shutil.copyfile(CAMPAIGN/"inputs.tsv",controls/"inputs.tsv")
    inputs = r.rows(controls/"inputs.tsv","\t")
    allocations={(row["dataset"], int(row["bound_cores"])): int(row["allocated_cpus"])
                 for row in r.rows(controls/"cases.tsv","\t")}
    lineage=dict(COIL20="rebuild",MNIST="rebuild",flow18="alternative",
                 imagenet="alternative",deep1b10m="alternative")
    write_json(controls/"verified-inputs.json",dict(job="1758350",rank=30,source=r.SOURCE,
        datasets=[dict(row,kind=lineage.get(row["dataset"],"original")) for row in inputs]))
    files=["inputs.tsv","verified-inputs.json","source-lock.tsv","terminal.tsv"]
    (controls/"controls.sha256").write_text(seal(controls,[*files,"cases.tsv"]))
    (controls/"PREPARED.sha256").write_text(seal(controls,[*files,"controls.sha256"]))
    binding=dict(prepared=r.digest(controls/"PREPARED.sha256"),
                 frozen_controls=r.digest(controls/"controls.sha256"))
    dispatcher=[]
    previous={}
    job=19000
    wanted={("COIL20",1,"tsne"),("COIL20",40,"umap"),("MNIST",40,"tsne"),
            ("MNIST",32,"tsne"),("deep1b10m",1,"umap")}
    for source in inputs:
        dataset=source["dataset"]
        directory=run/dataset
        directory.mkdir()
        accounting=[]
        for width in r.WIDTHS:
            alloc=allocations[dataset,width]
            lane="deep1b" if dataset=="deep1b10m" else "other"
            for phase,slots in (("first",(0,3)),("repeats",(1,2,4,5))):
                job += 1
                dependency=previous.get(lane,"-")
                previous[lane]=str(job)
                dispatcher.append(dict(array_job_id=job,phase=phase,dataset=dataset,
                    bound_cores=width,array_slots=",".join(map(str,slots))+"%1",
                    dependency=dependency,lane=lane,scheduler_dependency=dependency))
                for slot in slots:
                    method="tsne" if slot<3 else "umap"
                    seed=42+slot%3
                    raw=job*10+slot
                    passing=(dataset,width,method) in wanted
                    state,code=("COMPLETED","0:0") if passing else ("TIMEOUT","0:0")
                    accounting.append("|".join(map(str,(raw,f"{job}_{slot}",state,code,
                        alloc,"synthetic-1","01:10:30","2026-12-14T00:00:00"))))
                    if passing:
                        make_case(run,source,width,method,seed,raw,alloc)
        (directory/"slurm-raw.tsv").write_text("\n".join(accounting)+"\n")
    with (run/"submission.tsv").open("w",newline="") as stream:
        table=csv.DictWriter(stream,fieldnames=dispatcher[0],delimiter="\t")
        table.writeheader()
        table.writerows(dispatcher)
    return controls,run,binding


def make_case(run, source, width, method, seed, raw, alloc):
    dataset=source["dataset"]
    base=run/dataset/f"core-{width}"/f"{method}-seed{seed}"
    base.mkdir(parents=True)
    (base/"exit-code").write_text("0\n")
    if dataset=="deep1b10m" and seed!=42:
        write_json(base/"replication-policy.json",dict(status=r.SKIP,baseline_case="umap-seed42",
            baseline_call_seconds=4100,cutoff_seconds=3600,worker_started=False))
        return
    for f in ("source-lock.tsv","runtime-binding.tsv"):
        shutil.copyfile(run/f,base/f)
    (base/"embedding.terminal").write_text(f"{raw}\n")
    (base/"slurm.txt").write_text(f"JobId={raw} CPUs/Task={alloc} NumCPUs={2*alloc}\n")
    (base/"image.sha256").write_text(r.IMAGE+"  cpu.sif\n")
    x="Engineered mixed model" if dataset=="MNIST" and width==32 and seed==43 else "Fixture Xeon"
    write_json(base/"hardware.json",dict(lscpu=[dict(field="Model name:",data=x)]))
    (base/"process-peak.txt").write_text("Maximum resident set size (kbytes): 600000\n")
    plan=dict(dataset=dataset,method=method,seed=seed,workers=width,physical_cpu_count=width,
        rows=int(source["rows"]),features=int(source["features"]),backend="cpu",storage="resident",
        input=source["input"],input_sha256=source["input_sha256"],logical_cpu_ids=list(range(width)),
        neighbor_manifest_sha256=source["graph_manifest_sha256"])
    write_json(base/"plan.json",plan)
    start=4100 if dataset=="deep1b10m" else float(seed)
    team=1 if dataset=="COIL20" else width
    write_json(base/"result.json",dict(status="pass",actual_optimizer="cpu",method=method,seed=seed,
        storage="resident",knn_seconds=0,requested_host_workers=width,
        input_sha256=source["input_sha256"],measured_input_graph_recall=.99,
        neighbor_manifest_sha256=source["graph_manifest_sha256"],full_embedding_seconds=start,
        quality=dict(trustworthiness_at_30=.962,preservation_at_30=.6),rss_through_call_kib=524288,
        native_worker_scope="native_resident_optimizer_team",native_host_workers=team))


@contextmanager
def mutate(file):
    previous = file.read_bytes()
    try:
        yield
    finally:
        file.write_bytes(previous)


def refuse(controls, run, binding, reason):
    try:
        r.collect(controls,run,**binding)
    except ValueError as error:
        assert reason in str(error),str(error)
    else:
        raise AssertionError("Provisional or mismatched evidence accepted")


with TemporaryDirectory(prefix="fer-ada-publication-test.") as directory:
    root=Path(directory)
    c,run,pins=fixture(root)
    output=root/"output"
    r.publish(output,*r.collect(c,run,**pins))
    result=json.loads((output/"publication-audit.json").read_text())
    assert result["terminal_cases"]==648 and result["groups"]==216
    assert result["group_dispositions"]==dict(complete=3,single_repetition=1,incomplete=212)
    assert r"43.000" in (output/"supplement-s9.tex").read_text()
    umap=(output/"supplement-s10.tex").read_text()
    assert r"4100.000${}^{\dagger}$" in umap and r"43.000${}^{\ast}$" in umap
    assert r"0.50${}^{\ast}$" in umap and r"--${}^{\ddagger}$" in umap
    assert all(line.count("&")==9 for line in umap.splitlines() if line.endswith(r" \\"))
    assert "Three fits closed with differing CPU model" in (
        output/"medians-and-dispositions.csv").read_text()
    accounting=run/"COIL20/slurm-raw.tsv"
    with mutate(accounting):
        accounting.write_text(accounting.read_text().replace("COMPLETED","RUNNING",1))
        refuse(c,run,pins,"requires terminal Slurm work")
    with mutate(accounting):
        accounting.write_text("\n".join(accounting.read_text().splitlines()[1:])+"\n")
        refuse(c,run,pins,"Missing planned Slurm terminal identity")
    large=run/"MNIST/core-40/tsne-seed42/result.json"
    with mutate(large):
        value=json.loads(large.read_bytes())
        value["native_host_workers"]=32
        write_json(large,value)
        refuse(c,run,pins,"Invalid native worker count")
    altered=run/"COIL20/core-40/umap-seed42/plan.json"
    with mutate(altered):
        value=json.loads(altered.read_bytes())
        value["input"]="/wrong-row-cohort"
        write_json(altered,value)
        refuse(c,run,pins,"Plan differs from registered dataset")
    image=run/"MNIST/core-40/tsne-seed42/image.sha256"
    with mutate(image):
        image.write_text("2"*64+"  wrong.sif\n")
        refuse(c,run,pins,"wrong base image")
    policy=run/"deep1b10m/core-1/umap-seed43/replication-policy.json"
    with mutate(policy):
        value=json.loads(policy.read_bytes())
        value["worker_started"]=True
        write_json(policy,value)
        refuse(c,run,pins,"Invalid one-repetition disposition")
    refuse(c,run,dict(pins,prepared="0"*64),"graph preparation/controls seal differs")

print("648 terminal case fixture passed. Early publication, missing tasks, false large teams, graph lineage, invalid skips and mixed-hardware medians were checked.")
