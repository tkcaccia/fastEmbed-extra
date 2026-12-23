"""Check the two-owner budget and tie rule with a brute-force oracle."""
from itertools import product
import numpy as np
from two import partition_cut

rng = np.random.default_rng(783)
train = np.arange(32)
screen = np.arange(32, 40)
for target in (.75, .9, .999, 1):
    for _ in range(20):
        refs = rng.integers(2, size=40)[:, None] == np.arange(2)
        gap = rng.integers(1, 7, size=(40, 2)) * ~refs
        gold = rng.integers(0, 32, size=(8, 5))
        owners = refs[gold]

        def evaluate(cut):
            visits = gap <= cut
            covered = (visits[screen, None, :] & owners).any(2).mean()
            loads = visits[train].sum(0)
            return covered, (max(loads), sum(loads))

        cut = partition_cut(gap, refs, train, screen, gold, target)
        coverage, load = evaluate(cut)
        possible = [evaluate(pair) for pair in product(range(7), repeat=2)]
        assert coverage >= target
        assert load == min(cost for hit, cost in possible if hit >= target)
try:
    partition_cut(gap, refs, screen, screen, gold, 1)
except ValueError:
    pass
else:
    raise AssertionError('Training and screening overlap accepted')
print('Two-shard routing passed 80 exhaustive budget checks and the overlap check.')
