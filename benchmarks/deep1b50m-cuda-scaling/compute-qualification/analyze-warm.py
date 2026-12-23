#!/usr/bin/env python3
"""Inspect extracted compute-qualification records. No remote calls or writes."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def num(x):
    return type(x) in (int, float) and math.isfinite(x)


def vec(x):
    return x if isinstance(x, list) else ([x] if num(x) else [])


def pair(x):
    return len(vec(x)) == 2 and all(num(v) and v > 0 for v in x)


def aggregate(values, fn=median):
    values = [x for x in values if num(x)]
    return fn(values) if values else None


def columns(rows, fn=median):
    good = [vec(row) for row in rows if vec(row)]
    if not good or len(set(map(len, good))) != 1:
        return None
    return [aggregate(col, fn) for col in zip(*good)]


def analyze(root):
    if (root / 'records').is_dir():
        root = root / 'records'
    issues, missing = [], []

    def read(path, key=None):
        if not path.is_file():
            missing.append(key or path.name)
            return {}
        try:
            row = json.loads(path.read_text())
            if not isinstance(row, dict) or not row or (key and row.get('case') != key):
                raise ValueError('unexpected record identity')
            return row
        except (ValueError, OSError) as e:
            issues.append(f'{path.name}: {e}')
            return {}

    def get(key):
        return read(root / 'metrics' / (key + '.json'), key)

    def check(ok, label):
        if not ok:
            issues.append(label)

    def below(v, limit):
        return num(v) and 0 <= v < limit

    audit = read(root / 'monitor' / 'resource-audit.json')
    if audit:
        check(audit.get('exit') == 0, 'worker exit')
        check(audit.get('remaining_contexts') == [], 'GPU cleanup')
    stages = audit.get('stages') or {}
    smoke = get('input')
    if smoke:
        check((smoke.get('n'), smoke.get('gpus'), smoke.get('neighbors')) ==
              (131075, 2, 30), 'smoke input')
    warm = get('warm-input')
    if warm:
        check([warm.get(k) for k in ['n','neighbors','perplexity','rounds']] ==
              [1000000, 30, 30, 3], 'warm input')
    for key in ['complete','warm-complete']:
        row = get(key)
        if row:
            check((row.get('tSNE_iterations'),row.get('UMAP_epochs')) ==
                  (2,5), key + ' schedule')
    smoke_errors = {}
    for name in ['pca','tsne','external','fresh']:
        r = get(name + '-audit')
        val = r.get('projection_subspace_error' if name == 'pca' else 'relative_error')
        smoke_errors[name] = val
        if r:
            check(below(val, 1e-4 if name == 'pca' else 1e-3), name + ' smoke error')
    fixture = get('affinity-fixture')
    for k in ('weighted_error','uniform_error'):
        smoke_errors[k] = fixture.get(k)
        if fixture:
            check(below(fixture.get(k), 1e-3), k)
    for d in (2,3):
        key = f'reversed-owners-{d}d'
        r = get(key)
        if r:
            check(r.get('exact') is True, key)
    r = get('knn-audit')
    if r:
        check(r.get('replicated_above_target') is True, 'smoke recall')
    names = ['knn-auto','knn-sharded','knn-replicated','pca-1','pca-2']
    methods = ['tsne','external','fresh']
    names += [f'{m}-timing-{d}' for m in methods for d in (1,2)]
    errors, modes, seen = {}, {}, {}
    for m in methods:
        keys = [f'warm-{i}-{m}-error' for i in range(1,4)]
        es = [get(key) for key in keys]
        errors[m] = [e.get('relative_l2') for e in es]
        for key,e in zip(keys,es):
            if e:
                check(e.get('within_tolerance') is True and
                      below(e.get('relative_l2'),1e-3), key)
    for name in names:
        keys = [f'warm-{i}-{name}' for i in range(1,4)]
        rows = [get(key) for key in keys]
        seen[name] = rows
        samples = [stages.get(key) or {} for key in keys]
        elapsed = [r.get('seconds') for r in rows]
        if not any(rows) and not any(samples):
            continue
        info = dict(seconds=elapsed, median_s=aggregate(elapsed),
            samples=[s.get('samples') for s in samples],
            peak_RSS_MiB=aggregate([s.get('peak_sampled_RSS_MiB') for s in samples],max),
            peak_total_VRAM_MiB=aggregate([s.get('peak_total_GPU_MiB') for s in samples],max),
            peak_card_MiB=columns([s.get('peak_per_GPU_MiB') for s in samples],max),
            median_util_pct=columns([s.get('mean_per_GPU_percent') for s in samples]))
        for key,row in zip(keys,rows):
            if not row:
                continue
            check(num(row.get('seconds')) and row['seconds'] > 0, key + ' elapsed')
            if audit and key not in stages:
                missing.append(key + ' monitor')
            if name.startswith('knn-'):
                recall = row.get('recall') or {}
                rs = [recall.get(k) for k in ('screen','holdout')]
                info.setdefault('recall_screen_holdout',[]).append(rs)
                check(all(num(v) and 0 <= v <= 1 for v in rs), key + ' recall')
                if name == 'knn-replicated':
                    check(all(num(v) and .99 < v <= 1 for v in rs), key + ' recall target')
                if name != 'knn-auto':
                    detail = row.get('query_detail') or {}
                    qr = detail.get('device_query_rows')
                    info['queries_by_card'] = qr
                    check(pair(qr) and (sum(qr)==1000000 if name=='knn-replicated'
                          else qr == [1000000,1000000]), key + ' query split')
                    check(pair(detail.get('device_query_seconds')), key + ' query seconds')
                    check(row.get('index_build_count') == (1 if name=='knn-replicated'
                          else 2), key + ' build count')
            elif name.startswith('pca-'):
                check(below(row.get('projection_error'),1e-4), key + ' PCA error')
                info['rows_by_card'] = row.get('rows')
                for step in ['covariance','projection']:
                    work = vec((row.get('rows') or {}).get(step))
                    check(len(work)==int(name[-1]) and all(num(v) and v>0 for v in work)
                          and sum(work)==1000000, key + ' ' + step)
            elif not name.startswith('tsne'):
                work = vec(row.get('edge_visits'))
                info['edge_visits'] = work
                check(len(work)==int(name[-1]) and all(num(v) and v>0 for v in work),
                      key + ' UMAP work')
                if name.endswith('-2'):
                    control = seen[name[:-1]+'1'][keys.index(key)]
                    control_work = vec(control.get('edge_visits'))
                    if control_work and all(num(v) for v in work+control_work):
                        check(sum(work)==sum(control_work), key + ' UMAP total work')
                    if num(control.get('nnz')) and num(row.get('nnz')):
                        check(control['nnz']==row['nnz'], key + ' matched graph nnz')
            elif name.endswith('-2'):
                if name.startswith('tsne'):
                    edges = row.get('attraction_edges')
                    info['attraction_edges'] = edges
                    check(pair(edges) and sum(edges)==30000000, key + ' attraction work')
                    check(pair((row.get('cuda_stages') or {}).get('per_device_attraction')),
                          key + ' attraction seconds')
            if row.get('optimizer'):
                info['optimizer'] = row['optimizer']
        for col in ('build_seconds','query_wall','replication_seconds','initialization','optimization'):
            val = aggregate([r.get(col) for r in rows])
            if val is not None:
                info['median_'+col] = val
        for section,col in [('query_detail','device_query_seconds'),
                            ('cuda_stages','per_device_attraction')]:
            vals = columns([(r.get(section) or {}).get(col) for r in rows])
            if vals:
                info['median_'+col]=vals
        phases = [r.get('device_phases') for r in rows]
        phases = [p for p in phases if isinstance(p,list) and len(p)==4]
        if phases:
            info['median_phase_seconds_by_card'] = {
                phase:columns([p[j] for p in phases]) for j,phase in
                enumerate(['edges_and_staging','reduce_scatter','owner_update','all_gather'])}
        modes[name] = {k:v for k,v in info.items() if v is not None}
    ratios = {}
    pairs = [('knn-auto','knn-sharded'),('knn-auto','knn-replicated'),
             ('knn-sharded','knn-replicated'), ('pca-1','pca-2')]
    pairs += [(m+'-timing-1',m+'-timing-2') for m in methods]
    for a,b in pairs:
        if a not in modes or b not in modes:
            continue
        pairs_ok = [(x,y) for x,y in zip(modes[a]['seconds'],modes[b]['seconds'])
                    if num(x) and num(y) and x>0 and y>0]
        if pairs_ok:
            x,y = zip(*pairs_ok)
            ratios[a+'/'+b] = dict(rounds=len(x),ratio_of_paired_medians=median(x)/median(y))
    return dict(valid=not issues and not missing, complete=not missing,
        worker_exit=audit.get('exit'), cleanup_verified=audit.get('remaining_contexts')==[],
        issues=issues, missing=missing,
        scope='1M rows, 3 warmed rounds, 2 t-SNE steps and 5 UMAP epochs. Sampled memory includes all visible cards. Timing ratios above 1 favor the denominator.',
        thresholds=dict(replicated_recall_min_exclusive=.99,pca_max_exclusive=1e-4,
                       embedding_relative_L2_max_exclusive=.001),
        smoke_errors=smoke_errors, warm_relative_L2=errors,
        ratios=ratios, warm=modes)


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return float(f'{x:.7g}') if math.isfinite(x) else None
    return x


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records',type=Path)
    args = parser.parse_args()
    print(json.dumps(clean(analyze(args.records)), allow_nan=False,separators=(',',':')))
