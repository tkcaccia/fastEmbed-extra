#!/usr/bin/env python3
"""Verify Figure 2 controls and timings without package installation or hardware.

Public check: python3 -B replay_figure2_controls.py controls.csv workstations.csv
Regeneration from the source archives: append --extract SEALED_BUNDLE CAPTURES
LINUX_WORKER MAC_WORKER FASTEMBEDR_REPOSITORY. The local repository must contain
the locked package commit. The sealed bundle and captures are separate inputs.
The private archives are never needed to compare controls against the plot.

Resident initialization comes directly from settings.initialization. The
file-backed receipts record the initialization backend only. For these cases
we infer PCA from the SHA-verified worker.R (lines 151-154) and locked package
R/full_backed_pipeline.R (lines 139-157). This is not evidence of identical
starting coordinates, or of which specific file-backed PCA solver ran.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from decimal import Decimal

FIELDS = ('site', 'rows', 'backend', 'storage', 'seed', 'effective_perplexity',
          'effective_neighbors', 'early_iterations', 'ordinary_iterations',
          'initialization', 'fit_sha256', 'time_s')
SIZES = (1000000, 2000000, 5000000, 10000000, 20000000, 50000000)
BACKENDS = {'linux': ('cpu', 'cuda'), 'mac': ('cpu', 'metal')}
PACKAGE = 'fb0ed787053fd0d807d6f2b50cd62e18997c143a'
PIPELINE = 'c7ad55bfa5d5db600320bb498a36aafec34301a73774dfcf7df2b939cd9485d8'
WORKERS = {'linux': 'fd4fdc586d3f49f0c9dae335d8e6e77c408b1bee1eb16f46cb371d654b64afe8',
           'mac': '822452de02a750dea0100df4666f745265750b46efb1d1295427904b7c993094'}
SEALS = {
    'attempts.csv': '75e359d9f8a596bd7c4375839599dd40d8edb7093a7958731450324082ff5050',
    'results-50m.csv': '9065322d56bb0597a702e1b6302fc8bdfe0a339e79aa175af6c213a81c2a7d16',
    'linux-50m-capture.json': '14b1c98718f52fb62e6b29380b70d2f63b0f1c3cdc93847d2b7373b845758c5a',
    'mac-50m-capture.json': 'b610f6684e6df38d1a2a09dc11711225939b27d87ef17bb065f31af37be6e437',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(row):
    return row['site'], int(row['rows']), row['backend'], row['storage']


def expected():
    result = {}
    for site, backends in BACKENDS.items():
        for n in SIZES:
            for backend in backends:
                for storage in ('resident', 'file_backed'):
                    refused = (site == 'linux' and storage == 'resident' and
                               n >= (10000000 if backend == 'cpu' else 20000000))
                    result[site, n, backend, storage] = (() if refused else
                        (42,) if n == 50000000 else (42, 43, 44))
    return result


def extract(bundle, captures, linux_worker, mac_worker, repo):
    for site, path in [('linux', linux_worker), ('mac', mac_worker)]:
        check(sha(path.read_bytes()) == WORKERS[site], 'worker source differs')
    pipeline = subprocess.check_output(
        ['git', '-c', 'protocol.allow=never', '-C', str(repo), 'show',
         PACKAGE + ':R/full_backed_pipeline.R'],
        env=dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_NO_REPLACE_OBJECTS='1'))
    check(sha(pipeline) == PIPELINE, 'PCA initializer source differs')
    archive = {}
    for name, digest in SEALS.items():
        archive[name] = (bundle / name).read_bytes()
        check(sha(archive[name]) == digest, 'unmatched source archive ' + name)
    large = {s: json.loads(archive[s + '-50m-capture.json']) for s in BACKENDS}
    result = []
    for table, success in [('attempts.csv', 'pass'), ('results-50m.csv', 'single_planned')]:
        for row in csv.DictReader(io.StringIO(archive[table].decode())):
            if row['method'] != 'tsne' or row['status'] != success:
                continue
            site, n, backend, storage = key(row)
            seed = int(row['seed'])
            item = f'full/n{n}/{backend}-{storage}-tsne-s{seed}/'
            if n == 50000000:
                lock = json.loads(large[site]['full/campaign-lock.json'])
                check(row['source'] == PACKAGE, '50M package mismatch')
                fit_bytes = large[site][item + 'fit.json'].encode()
                plan = json.loads(large[site][item + 'fit-plan.json'])
            else:
                lock = {k: json.loads(row[k]) for k in ('source_code_sha256', 'package_source')}
                path = captures / site / item
                fit_bytes = (path / 'fit.json').read_bytes()
                plan = json.loads((path / 'fit-plan.json').read_bytes())
            check(lock['source_code_sha256']['worker.R'] == WORKERS[site]
                  and lock['package_source']['fastEmbedR'] == PACKAGE, 'run source mismatch')
            check(sha(fit_bytes) == row['fit_sha256'], 'unsealed fit ' + item)
            fit = json.loads(fit_bytes, parse_float=Decimal)
            check(plan['rows'] == n and plan['backend'] == backend and plan['seed'] == seed
                  and plan['method'] == fit['method'] == 'tsne' and fit['storage'] == storage
                  and fit['requested_backend'] == backend and fit['seed'] == seed
                  and fit['actual_backend'] == row['actual_backend']
                  and backend in fit['actual_backend'].split('_')
                  and fit['knn_seconds'] == 0 and fit['fit_seconds'] == Decimal(row['time_s']),
                  'fit metadata mismatch ' + item)
            controls = fit['affinity_settings']
            scheduled = [plan['controls'][k] for k in ('perplexity', 'k', 'early', 'ordinary')]
            effective = [controls[k] for k in FIELDS[5:9]]
            check(effective == scheduled, 'planned and effective controls differ ' + item)
            if storage == 'resident':
                init = fit['settings']['initialization']
            else:
                check(fit['initializer'] == backend, 'initializer backend mismatch ' + item)
                init = 'pca_source_inferred'
            result.append([site, n, backend, storage, seed, *effective, init,
                           sha(fit_bytes), row['time_s']])
    buf = io.StringIO(newline='')
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(FIELDS)
    writer.writerows(sorted(result))
    return buf.getvalue()


def verify(controls, public):
    grid = expected()
    times = {k: {} for k in grid}
    hashes = set()
    records = csv.DictReader(io.StringIO(controls))
    check(tuple(records.fieldnames) == FIELDS, 'incorrect column names')
    for row in records:
        k = key(row)
        seed = int(row['seed'])
        check(k in grid and seed in grid[k] and seed not in times[k], 'unexpected fit or repeat')
        check(None not in row and [row[f] for f in FIELDS[5:9]] == ['30','30','250','500'],
              'incorrect effective controls')
        init = ('pca_source_inferred' if k[3] == 'file_backed' else
                'pca_blocked_covariance' if k[1] == 50000000 else 'pca_rsvd')
        check(row['initialization'] == init, 'unexpected initialization')
        h = row['fit_sha256']
        check(re.fullmatch('[a-f0-9]{64}', h) and h not in hashes, 'invalid or duplicate receipt')
        hashes.add(h)
        t = Decimal(row['time_s'])
        check(t.is_finite() and t > 0, 'invalid elapsed time')
        times[k][seed] = t
    check(len(hashes) == 117, 'expected 117 distinct completed fits')
    seen = set()
    with public.open(newline='', encoding='utf-8') as source:
        for row in csv.DictReader(source):
            if row['method'] != 'tsne':
                continue
            k = key(row)
            check(k in grid and k not in seen, 'unexpected or duplicate summary cell')
            seen.add(k)
            check(tuple(sorted(times[k])) == grid[k] and int(row['fits']) == len(grid[k]),
                  'fit count or seed mismatch for ' + str(k))
            status = {0:'native_ram_limit', 1:'single_planned', 3:'measured'}[len(grid[k])]
            check(row['status'] == status, 'cell status mismatch for ' + str(k))
            observed = [row[c] for c in ('time_s_min', 'time_s', 'time_s_max')]
            t = list(times[k].values())
            if t:
                check(list(map(Decimal, observed)) == [min(t), median(t), max(t)],
                      'reported timing differs for ' + str(k))
            else:
                check(observed == ['', '', ''], 'RAM refusal must have no time')
    check(seen == set(grid), 'missing public summary cells')
    # Protect the mapping of receipt fingerprints and times to individual seeds.
    check(sha(controls.encode()) == '6949ae709d7a1e0d52879dffa6e803e3708af0407f62f6f44b51791ee5fe380b',
          'controls differ from the verified extraction')
    print('Verified 117 fits, 43 measured cells, 5 memory refusals and 129 timing statistics.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('controls', type=Path)
    parser.add_argument('workstations', type=Path)
    parser.add_argument('--extract', type=Path, nargs=5,
                        metavar=('BUNDLE', 'CAPTURES', 'LINUX_WORKER', 'MAC_WORKER', 'REPO'))
    args = parser.parse_args()
    if args.extract:
        data = extract(*args.extract)
        verify(data, args.workstations)
        if args.controls.exists():
            check(args.controls.read_bytes() == data.encode(), 'existing CSV differs')
        else:
            with args.controls.open('x', newline='', encoding='utf-8') as output:
                output.write(data)
    verify(args.controls.read_text(encoding='utf-8'), args.workstations)
