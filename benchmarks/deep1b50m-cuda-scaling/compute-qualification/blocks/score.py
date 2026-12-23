"""Score only completed runs, preserving the exact sample and graph controls."""
from pathlib import Path
import json, sys
import numpy as np
from quality import measure,store,require

path,n,out=Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3])
audit=json.loads((out/"watch/resource-audit.json").read_text())
require(audit["exit"]==0 and not audit["remaining_contexts"],"Incomplete GPU cleanup")
with path.open('rb') as f:
    rows,p=np.fromfile(f,"<i4",2)
require(2000<=n<=rows and p==96,"wrong input")
x=np.memmap(path,dtype='<f4',mode='r',offset=8,shape=(n,96))
cases={}
for line in (out/'watch/worker.log').read_text().splitlines():
    if not line.startswith('OK '): continue
    _,tag,rows,edges,epochs,secs=line.split()
    require(tag not in cases and int(rows)==n and float(secs)>0,"bad case")
    cases[tag]=dict(epochs=int(epochs),directed_edges=int(edges),optimizer_s=float(secs))
require(len(cases)>0 and cases.keys()==audit['stages'].keys(),"incomplete stages")
scores=measure(x,{k: out/(k+'.f32') for k in cases},n)
for name,val in scores['layouts'].items():
    print(name,cases[name]['optimizer_s'],*(round(float(y),5) for y in val['metrics'][30].values()))
    val.update(cases[name])
store(out/'scores.json',scores)
