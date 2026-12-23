import json,sys,hashlib,os
from pathlib import Path
root=Path(sys.argv[1])
n=int(sys.argv[2])
a=json.loads((root/'graph-audit.json').read_text())
if not (a['verified'] and a['rank']==30 and a['rows']==n):
    raise ValueError("Wrong graph")
for filename in ("knn.indices.u32","knn.distances.f32"):
    p=root/filename
    expected=next(x for x in a['parts'] if Path(x['path'])==p)
    if p.stat().st_size!=120*n: raise ValueError(p)
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    if h.hexdigest()!=expected['sha256']: raise ValueError("Different bytes")
    print(filename,n,h.hexdigest())
