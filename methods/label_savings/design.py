"""Outcome-blind funding of distinct development-person labels for frozen T1."""
import hashlib
import itertools
import json
import math

import pandas as pd


SOURCES = ('HRS', 'ELSA', 'SHARE', 'MHAS')
GRID = (20, 40, 60, 80, 100)
SEED = 20261209
KEYS = ['source', 'person', 'household']


def prepare_people(frame):
    """Keep identifiers only. Never silently remove or relabel duplicate people."""
    people = frame.loc[:, KEYS].copy()
    if people.isna().any().any():
        raise ValueError('Missing development identity or household')
    for col in KEYS:
        people[col] = people[col].astype(str)
        if people[col].str.strip().eq('').any():
            raise ValueError('Blank development identity or household')
    if set(people.source) != set(SOURCES):
        raise ValueError('All and only the four development sources are required')
    if people.duplicated(['source', 'person']).any():
        raise ValueError('Roster must have exactly one row per source/person')
    return people.sort_values(['source', 'person']).reset_index(drop=True)


def _hash(tag, src, key):
    data = json.dumps([SEED, tag, src, key], ensure_ascii=False, separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(data.encode('utf8')).digest()[:8], 'big')


def pilot_split(people):
    """Shared 10% simple random pilot; validation ~1/3 of its households per source."""
    p = prepare_people(people)
    ids = list(zip(p.source, p.person))
    order = sorted(range(len(p)), key=lambda i: (_hash('pilot', *ids[i]), ids[i]))
    pilot = p.iloc[sorted(order[:len(p) // 10])]
    validation_households = set()
    for source in SOURCES:
        households = set(pilot.loc[pilot.source.eq(source), 'household'])
        if len(households) < 2:
            raise ValueError('Insufficient independent pilot households for every development source')
        ranked = sorted(households, key=lambda h: (_hash('pilot-validation-household', source, h), h))
        validation_households.update((source, h) for h in ranked[:max(1, len(ranked) // 3)])
    mask = [(s, h) in validation_households for s, h in zip(pilot.source, pilot.household)]
    return pilot.loc[[not x for x in mask]].reset_index(drop=True), pilot.loc[mask].reset_index(drop=True)


def shapley(utilities):
    """Exact four-source contributions for development AUROC utility, empty=0.5."""
    required = {frozenset(c) for k in range(5) for c in itertools.combinations(SOURCES, k)}
    if set(utilities) != required or utilities[frozenset()] != .5:
        raise ValueError('Expected all 16 development coalition utilities, empty utility 0.5')
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in utilities.values()):
        raise ValueError('Coalition utility is not a finite AUROC')
    weights = [math.factorial(k) * math.factorial(3-k) / math.factorial(4) for k in range(4)]
    phi = {s: math.fsum(weights[len(c)] * (utilities[c | {s}] - utilities[c])
                        for c in required if s not in c) for s in SOURCES}
    if not math.isclose(sum(phi.values()), utilities[frozenset(SOURCES)] - .5, abs_tol=1e-12):
        raise ArithmeticError('Shapley efficiency check failed')
    return phi


def acquisition(people, phi):
    """Nested label rosters. Same pilot and priorities for both arms; no outcome input."""
    p = prepare_people(people)
    if set(phi) != set(SOURCES) or not all(math.isfinite(x) for x in phi.values()):
        raise ValueError('Expected a finite development contribution for each source')
    tr, va = pilot_split(p)
    seed = set(zip(tr.source, tr.person)) | set(zip(va.source, va.person))
    # Twelve decimals remove meaningless machine-epsilon differences between tied sums.
    values = {s: round(phi[s], 12) for s in SOURCES}
    weights = {s: 1 + sum(v < values[s] for v in values.values())
               + .5*(sum(v == values[s] for v in values.values())-1) for s in SOURCES}
    ids = list(zip(p.source, p.person))
    first = [i for i, key in enumerate(ids) if key in seed]
    logkeys = {i: -math.log(((_hash('additional-label', *key) >> 11)+1) / (2**53+1))
               for i, key in enumerate(ids) if key not in seed}
    rosters = {}
    for arm in ('random', 'guided'):
        ranking = sorted(logkeys, key=lambda i: (logkeys[i]/(weights[ids[i][0]] if arm == 'guided' else 1), ids[i]))
        for pct in GRID:
            size = len(p)*pct//100
            which = sorted(first + ranking[:size-len(first)])
            rosters[arm, pct] = p.iloc[which].reset_index(drop=True)
    return rosters
