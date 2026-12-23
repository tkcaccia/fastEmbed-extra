"""Cross-check a retrieved four-card run and summarize the measured cells."""
from pathlib import Path
import sys
import json
import hashlib
import math


def read(path):
    return json.loads(path.read_text())


def require(ok, name):
    if not ok:
        raise ValueError(name)


def vec(x):
    return x if isinstance(x, list) else [x]


def verify(folder):
    job = read(folder / 'job-status.json')
    require(job['flavor'] == 'rtx-pro-6000x4', 'Unexpected GPU type')
    root = folder / 'records'
    plan = folder.parent / 'plan.json'
    if plan.exists():
        require(read(plan)['sources']==read(root/'sources.json'), 'Different package sources')
    require(hashlib.sha256((folder/'observations.tar.gz').read_bytes()).hexdigest()
            ==(folder/'sha256').read_text().split()[0], 'Archive checksum')
    a = read(root/'publication-status.json')
    result = dict(job=job, publication=a, versions=read(root/'sources.json'),
                  passed=False, stages={}, failures=[])
    for run, n in [('check',131075),('full',1000000)]:
        base = root / run
        if not base.exists():
            result['failures'].append('missing ' + run)
            continue
        control = read(base/'input.json')
        require(control['n'] == n and control['gpus'] == 4 and control['neighbors'] == 30,run)
        monitor = root / (run+'-monitor')
        report = read(monitor/'resource-audit.json')
        require(len({r[0] for r in read(monitor/'devices.json')}) == 4, 'Device count')
        if report['exit'] or report['remaining_contexts']:
            result['failures'].append(run + ' worker or context cleanup')
        if not (base/'complete.json').exists() or not read(base/'complete.json')['success']:
            result['failures'].append(run + ' validation')
        for failure in sorted(base.glob('failed-*.json')):
            result['failures'].append(read(failure))
        cells = {}
        for file in sorted(base.glob('*.json')):
            row = read(file)
            name = row['case']
            if name == 'common-start':
                result['graph_builder_movement_difference'] = row['relative_error']
            if 'relative_error' in row and row.get('short_test'):
                if not 0 <= row['relative_error'] < .002:
                    result['failures'].append(name)
            if 'seconds' not in row:
                continue
            require(name in report['stages'] and row['seconds'] > 0, name)
            mem = report['stages'][name]
            summary = dict(seconds=row['seconds'], samples=mem['samples'])
            if mem['samples']:
                rss = mem['peak_sampled_RSS_MiB']
                summary.update(ram_gib=rss / 1024 if rss is not None else None,
                    vram_per_gpu_gib=[v / 1024 for v in mem['peak_per_GPU_MiB']],
                    vram_all_gib=mem['peak_total_GPU_MiB']/1024,
                    activity=mem.get('mean_per_GPU_percent'))
            if 'recall' in row:
                values = list(row['recall'].values())
                require(len(values)==2 and all(0 <= x <= 1 for x in values), name)
                if min(values) <= .99:
                    result['failures'].append(run+' '+name+' recall')
                summary.update(recall=row['recall'], clears_099=min(values) > .99,
                               build=row['build_seconds'], search=row['query_wall'])
                if 'hybrid' in name:
                    query = row['query_detail']
                    require(row['index_build_count'] == 2 and row['replica_groups'] == 2, name)
                    rows = query['device_query_rows']
                    require(len(rows)==4 and sum(rows)==2*n and
                            rows[0]==rows[1] and rows[2]==rows[3] and
                            query['device_query_first']==[1,1,1+rows[0],1+rows[0]],name)
                    summary['device_rows'] = rows
            elif 'steps' in row:
                dev = vec(row['devices'])
                m = len(dev)
                require(dev == list(range(m)) and row['n']==n, name)
                require(row['opt_s'] > 0 and row['steps'] > 0, name)
                summary['optimizer_s']=row['opt_s']
                summary['initialization_s']=row['init_s']
                if name.startswith('tsne'):
                    if m > 1:
                        require(len(row['attraction_edges'])==m and sum(row['attraction_edges'])==30*n,name)
                        reps=row['repulsion_rows']
                        require(sum(reps)==n and len(reps)==m, name)
                        require(reps == [n] + [0] * (m - 1) and
                                row['fft_ownership'] == 'coordinator_global_fft', name)
                        summary.update(ownership=row['fft_ownership'], repulsion_rows=reps)
                else:
                    require(len(vec(row['edge_visits']))==m and min(vec(row['edge_visits'])) > 0,name)
                    work = row['graph_work']
                    if name.startswith(('fresh','graph')):
                        require(sum(vec(work['device_edges']))==row['graph_nnz'],name)
                        require(work['routing']==('cuda_exchange' if m>1 else 'cuda_local'),name)
                        if m>1:
                            require(not work['outgoing_records_regenerated'] and
                                min(work['cross_owner_records_via_cuda'])>0,name)
                        summary['graph_s']=work['seconds']
                    summary.update(optimizer_s=row['opt_s'], sync_s=row['sync_s'], init=row['init'],
                                   graph_edges=row['graph_nnz'], visits=sum(vec(row['edge_visits'])))
            cells[name] = summary
        require({'knn-1','knn-sharded-2','knn-sharded-4','knn-hybrid-4'} <= set(cells), run)
        result['stages'][run] = cells
    if (root/'scores.json').exists():
        scores = read(root/'scores.json')
        require(scores['rows']==1000000 and not scores['missing'], 'Incomplete score set')
        require(len(scores['layouts'])==15, 'Expected 15 full fits')
        for method in ('host','graph','fresh'):
            digests = {scores['layouts'][f'{method}-200-{m}']['sha256'] for m in (1,2,4)}
            require(len(digests)==1, method+' hash changed across GPU counts')
        for name, layout in scores['layouts'].items():
            require(layout['finite_rows']==scores['rows'], name)
            result['stages']['full'][name]['quality']=layout['metrics']
    else:
        result['failures'].append('No full fit score record')
    receipts = root/'quality'
    if (receipts/'SHA256SUMS').exists():
        for line in (receipts/'SHA256SUMS').read_text().splitlines():
            digest, file = line.split()
            require(Path(file).name.endswith('.json') and
                    hashlib.sha256((receipts/Path(file).name).read_bytes()).hexdigest()==digest,file)
        quality = read(receipts/'quality.json')
        vendor = read(receipts/'cuml.json')
        native = read(receipts/'native.json')
        require(native['graph_method'].startswith('reused audited') and
                native['repair']['changed_rows'] == 0, 'Expected one common graph')
        require({'raw-native','raw-replay','raw-cuml','start'} <= quality['layouts'].keys(),
                'Missing paired layout')
        v=vendor['arms']['raw']
        require({k:v['consumed'].get(k) for k in ('_knn_indices','_knn_dists','init')} ==
                dict(_knn_indices='verified',_knn_dists='verified',init='verified'),
                'Unconfirmed cuML inputs')
        require(v['knn']['logical_width']==30 and v['knn']['self_column']==0,
                'Invalid neighbor comparison')
        require(quality['layouts']['start']['sha256']==read(receipts/'source.json')['init_sha256'],
                'Different start')
        require(v['layout_sha256']==quality['layouts']['raw-cuml']['sha256'],
                'Different cuML layout')
        ctl=native['matched_controls']
        for key in ('min_dist','learning_rate','repulsion_strength','negative_sample_rate',
                    'random_state','n_epochs'):
            label={'repulsion_strength':'repulsion','negative_sample_rate':'negative_rate',
                   'random_state':'seed','n_epochs':'epochs'}.get(key,key)
            require(v['settings'][key] == ctl[label], 'Unequal control '+key)
        if (root/'scores.json').exists():
            require(quality['zero_based_rows_sha256']==scores['zero_based_rows_sha256'], 'Sample differs')
        result['quality'] = quality['layouts']
        result['matched'] = vendor['arms']
        for method, layout in quality['layouts'].items():
            require(layout['finite_rows']==1000000 and
                    all(0 <= x <= 1 for d in layout['metrics'].values() for x in d.values()),method)
    else:
        result['failures'].append('Missing quality checks')
    result['passed'] = (not result['failures'] and job['status']=='COMPLETED'
        and a['effective_exit']==0 and (root/'final-contexts.txt').read_bytes()==b'')
    return result


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2,allow_nan=False))
