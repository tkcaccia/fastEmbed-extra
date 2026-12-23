"""Reproduce the two-partition 1M screen and pack the two query streams."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from exact import load, digest, N, P, SEED
from route import balance, costs, calibrate, summarize

CENTERS = '9f5c7d3e36065ea809609e4ec58f58d2a96132c51342a1b6999ae8749e0b8f1e'
POLICIES = {
    'shared': '8861677387697a103b882bb156ef669217cdd29e58e3114243ef4c6acd5ff53c',
    'balanced': '30d667d297df1e9c0cbd890205ac2b112f340173c19ecba8283700f83295e911',
}


def partition_cut(margin, refs, train, screen, exact, target):
    """Minimize the larger training load under the screen's missed-edge budget."""
    if margin.shape[1] != 2 or refs.shape != margin.shape or not np.all(refs.sum(1) == 1):
        raise ValueError('Expected two disjoint reference partitions')
    if not 0 < target <= 1 or np.intersect1d(train, screen).size:
        raise ValueError('Invalid target or training overlap')
    # Each neighbor has one owner. Enumerate all divisions of the error
    # budget between the owners. Inclusive cutoffs retain ties.
    required = np.sort((margin[screen,None,:] * refs[exact]).reshape(-1,2), axis=0)[::-1]
    budget = len(required) - int(np.ceil(target * len(required)))
    dist = np.sort(margin[train], axis=0)

    def cost(pair):
        loads = [np.searchsorted(a, t, side='right') for a,t in zip(dist.T,pair)]
        return max(loads), sum(loads)

    return min(([float(required[i,0]), float(required[budget-i,1])]
                for i in range(budget+1)), key=cost)


def panel(work):
    locked = json.loads(Path(__file__).with_name('routes.json').read_text())['exact']
    with np.load(work/'exact.npz') as data:
        q, gold, train = (data[name] for name in ('q','gold','train'))
    ids = np.random.default_rng(SEED).choice(N, 65536+1536, replace=False)
    if (not np.array_equal(ids[:1536], q) or not np.array_equal(ids[1536:], train) or
            digest(gold) != locked['gold_sha256'] or digest(q.astype('<i8')) != locked['query_sha256']):
        raise ValueError('Unexpected exact neighbors, query split or training panel')
    return q, gold, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('mode', choices=POLICIES)
    args = parser.parse_args()
    work, mode = args.work, args.mode
    dest = work/mode
    dest.mkdir()
    x = load(args.input)
    q, gold, train = panel(work)
    centers = np.fromfile(work/'2-centers.bin','<f8').reshape(2,P)
    if digest(centers) != CENTERS:
        raise ValueError('Coarse centers differ from the measured run')
    start = time.monotonic()
    dist = costs(x, centers)
    shift = balance(dist[train])
    scores = dist + shift
    owner = scores.argmin(1)
    refs = owner[:,None] == np.arange(2)
    margin = (scores - scores.min(1)[:,None]) / np.maximum(dist[np.arange(N),owner,None],1e-12)
    if mode == 'shared':
        cutoff = calibrate(margin, refs, q[:512], gold[:512], .999)
    else:
        cutoff = partition_cut(margin, refs, train, q[:512], gold[:512], .999)
    mask = margin <= cutoff
    elapsed = time.monotonic() - start
    policy = np.r_[shift, cutoff].astype('<f8')
    if digest(policy) != POLICIES[mode] or not (mask & refs).any(1).all():
        raise ValueError('Changed policy or missing owner')
    result = summarize(mask, refs, q, gold, None)
    result.update(centers=CENTERS, threshold=cutoff, input=digest(x), routing_s=elapsed)
    (dest/'route2.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if result['hottest_query_fraction'] >= .9 or result['screen'] < .999 or result['heldout'] <= .99:
        raise ValueError('Rejected before timing')
    policy.tofile(dest/'2-policy.bin')
    q.astype('<i4').tofile(dest/'q.i32')
    gold.astype('<i4').tofile(dest/'gold.i32')
    np.asarray(result['reference_rows']+result['query_rows'], '<i4').tofile(dest/'2-counts.i32')
    ref, streams = dest/'ref', dest/'streams'
    ref.mkdir()
    streams.mkdir()
    x.tofile(streams/'all.queries')
    np.packbits(mask, axis=1, bitorder='little').tofile(ref/'masks')
    for j in range(2):
        index = np.flatnonzero(refs[:,j]).astype('<i4')
        index.tofile(ref/f'{j}.map')
        x[index].tofile(ref/f'{j}.ref')
        x[mask[:,j]].tofile(streams/f'{j}.queries')


if __name__ == '__main__':
    main()
