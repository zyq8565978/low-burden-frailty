"""Four-source values: exact Shapley and classical order-two Shapley interaction."""
from itertools import combinations
from math import factorial

PLAYERS = ("HRS", "ELSA", "MHAS", "SHARE")
MASKS = tuple(range(16))


def names(mask):
    return [p for i,p in enumerate(PLAYERS) if mask & (1 << i)]


def indices(values):
    if set(values) != set(MASKS):
        raise ValueError("Exact attribution requires all sixteen coalition utilities")
    p, interactions = {}, {}
    for i, name in enumerate(PLAYERS):
        a = 1 << i
        p[name] = sum(factorial(s.bit_count()) * factorial(3 - s.bit_count()) / 24 *
                      (values[s | a] - values[s]) for s in MASKS if not s & a)
    for (i, left), (j, right) in combinations(enumerate(PLAYERS), 2):
        a, b = 1 << i, 1 << j
        interactions[left + ":" + right] = sum(
            factorial(s.bit_count()) * factorial(2 - s.bit_count()) / 6 *
            (values[s | a | b] - values[s | a] - values[s | b] + values[s])
            for s in MASKS if not s & (a | b))
    return p, interactions


def allocate(strata, k):
    """Closest-to-proportional source × class quotas, at least one per observed stratum.
    Convex separable least-squares: successively allocate to largest current deficit;
    deterministic lexical tie-break; no target data. Python integer arithmetic.
    """
    sizes=dict(sorted(strata.items()))
    if min(sizes.values()) < 1 or not len(sizes) <= k <= sum(sizes.values()):
        raise ValueError("Infeasible person budget")
    n=sum(sizes.values()); out={s:1 for s in sizes}
    for _ in range(k-len(sizes)):
        best=max((s for s in sizes if out[s]<sizes[s]),key=lambda s:k*sizes[s]-n*out[s])
        out[best]+=1
    return out
