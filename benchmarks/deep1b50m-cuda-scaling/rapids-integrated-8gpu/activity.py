"""Summarize device activity in samples from an already audited run."""
import csv
import json
from pathlib import Path
import sys
from collections import Counter
from statistics import mean
from launch import require


def window(rows, cards):
    require(rows and all(set(s) == set(cards) for s in rows),
            "Empty or incomplete sampling window")
    active = [sum(v > 0 for v in s.values()) for s in rows]
    return dict(
        samples=len(rows),
        samples_by_active_card_count=dict(sorted(Counter(active).items())),
        mean_active_cards=mean(active),
        fraction_multiple_active=mean(k >= 2 for k in active),
        fraction_all_active=mean(k == len(cards) for k in active),
        active_samples=[sum(s[c] > 0 for s in rows) for c in cards],
        mean_busy_percent_by_card=[round(mean(s[c] for s in rows), 2) for c in cards])


def profile(path):
    receipt = json.loads((path/'receipt.json').read_text())
    fit = json.loads((path/'fit.json').read_text())
    cards = receipt['gpus']
    require(receipt['accepted'] and len(cards)==8, 'Need accepted results')
    groups = {}
    with (path/'samples.csv').open() as f:
        for row in csv.DictReader(f):
            group = groups.setdefault(float(row['monotonic_s']), {})
            require(row['uuid'] not in group, "Duplicate GPU")
            group[row['uuid']] = int(row['util_pct'])
    a, b, c = (fit[key] for key in ('fit_start', 'preprocess_end', 'fit_end'))
    result = {}
    for key, first, last in [('preparation',a,b),('layout_window',b,c)]:
        r = window([v for t,v in groups.items() if first <= t < last],cards)
        require(r['active_samples'] == receipt[key]['active_samples'] and
                r['mean_busy_percent_by_card'] == receipt[key]['mean_utilization_pct'],
                "Receipt disagreement")
        r['window_seconds'] = last - first
        result[key] = r
    return result


if __name__=='__main__':
    print(json.dumps(profile(Path(sys.argv[1])), indent=2))
