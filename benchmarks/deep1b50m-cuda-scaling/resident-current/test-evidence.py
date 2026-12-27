"""Exercise publication from temporary synthetic receipts, leaving no plots or data."""
import csv
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

t=runpy.run_path("test-import-rapids.py")
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    runs=[t["fixture"](root,i) for i in (1,2,4,8)]
    for folder,_ in runs:
        path=folder/"records/fit/umap.json"
        fit=json.loads(path.read_text())
        base = dict(read_bytes=0, write_bytes=0, cancelled_write_bytes=0)
        step = dict(base, read_bytes=2**35, write_bytes=65536)
        fit["storage_io"] = dict(status="measured", source="linux_proc_self_io",
                                 before=base, after=step, delta=step)
        fit["config"]["graph_build"]["routing"]="cuda_local" if folder==runs[0][0] else "cuda_exchange"
        path.write_text(json.dumps(fit))
    for failed,invalid in ((False,False),(True,False),(True,True),(False,True)):
        layout=root/(str(failed)+str(invalid))
        api=t["comparator"](layout,failed=failed,invalid=invalid)
        dest=layout/"out"
        subprocess.run([sys.executable,"-B","evidence.py","--source-sha256",runs[0][1],
            "--run-date",t["helpers"]["DATE"],"--output",dest,"--rapids",api,
            *[p for p,_ in runs]],check=True)
        subprocess.run(["sha256sum","--quiet","--check","SHA256SUMS"],cwd=dest,check=True)
        for cards in (1,2,4,8):
            data=json.loads((dest/f"native-g{cards}.json").read_text())["methods"]
            assert data["umap"]["process_io"]==step and data["knn"]["process_io"] is None
            assert len(data["umap"]["devices"])==cards
            assert not any("uuid" in t for t in data["umap"]["devices"])
        subprocess.run(["Rscript","--vanilla","render.R",dest/"figure6.csv",dest/"fixture.pdf"],check=True)
    pair = layout/"pair"
    cmd = [sys.executable,"-B","evidence.py","--pair","--source-sha256",runs[0][1],
           "--run-date",t["helpers"]["DATE"],"--output",pair,"--rapids",api]
    for indexes in ((0,2), (0,1,2,3)):
        wrong = subprocess.run(cmd + [runs[i][0] for i in indexes], capture_output=True)
        assert wrong.returncode and not pair.exists()
    subprocess.run(cmd + [runs[i][0] for i in (1,0)], check=True)
    subprocess.run(["sha256sum","--quiet","--check","SHA256SUMS"],cwd=pair,check=True)
    with (pair/"figure6.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12 and {row["allocation"] for row in rows} == {"1","2"}
    subprocess.run(["Rscript","--vanilla","render.R",pair/"figure6.csv",pair/"fixture.pdf","pair"],
                   check=True)
print("PASS receipt checks through Figure 6 for completed fits and verified CUDA failures")
