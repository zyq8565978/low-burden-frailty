"""T1 full-China paths. No data access, model fitting or persistence here.

Ordering, backgrounds and path arithmetic follow the released T1 score_t1.py,
flows.py and explain.py. The original 128-person truncation is removed.
Native prediction follows bench5070.native_scores for arbitrary query sizes.
"""
import hashlib

import numpy as np
from scipy.special import softmax


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def _matrix(x):
    x = np.asarray(x)
    _require(x.ndim == 2 and x.shape[1] == 58 and len(x) > 0
             and x.dtype.kind == "f" and not np.isinf(x).any(), "T1_MATRIX")
    return x


def _probabilities(p, n):
    p = np.asarray(p, dtype=float)
    _require(p.shape == (n, 3) and np.isfinite(p).all()
             and ((0 <= p) & (p <= 1)).all()
             and np.allclose(p.sum(axis=1), 1, atol=1e-5, rtol=0), "T1_PROBABILITIES")
    return p


def native_predict(model, x):
    """Sort/deduplicate once per call. Any failed native batch stops the run."""
    x = _matrix(x)
    sentinel = x.dtype.type(-9.e25)
    _require(np.isfinite(sentinel) and not (x == sentinel).any(), "T1_SENTINEL")
    u, inv = np.unique(np.where(np.isnan(x), sentinel, x), axis=0, return_inverse=True)
    u[u == sentinel] = np.nan
    inv = inv.ravel()
    _require(np.array_equal(u[inv], x, equal_nan=True), "T1_INVERSE")
    pp = np.empty((len(u), 3), dtype=float)
    for first in range(0, len(u), 1536):
        batch = u[first:first + 1536]
        pp[first:first + len(batch)] = _probabilities(model.predict_proba(batch), len(batch))
    return pp[inv]


def _sha(s):
    return hashlib.sha256(s.encode()).digest()


def _backgrounds(tr, xt):
    groups = tr.groupby(["db", "family"]).indices
    keys = sorted(groups)
    _require(0 < len(keys) <= 32, "T1_BACKGROUND_FORMS")
    chosen, seen = [], set()
    for k in keys:
        j = min(groups[k], key=lambda i: _sha("13|background|" + str(tr.person.iat[i]) + str(k)))
        chosen.append(j)
        seen.add(j)
    for j, db in enumerate(np.resize(sorted(tr.db.unique()), 32 - len(chosen))):
        remain = [i for i in np.flatnonzero(tr.db.eq(db)) if i not in seen]
        _require(remain, "T1_BACKGROUND_SOURCE")
        k = min(remain, key=lambda v: _sha(f"13|extra|{j}|{tr.person.iat[v]}|{tr.family.iat[v]}"))
        chosen.append(k)
        seen.add(k)
    _require(len(seen) == 32, "T1_BACKGROUND_COUNT")
    return xt[chosen]


def make_plan(tr, xt, cn, xq):
    """Return the original 32 training backgrounds and every four-person block."""
    xt, xq = _matrix(xt), _matrix(xq)
    _require(len(tr) == len(xt) and len(cn) == len(xq), "T1_ALIGNMENT")
    _require(not tr[["person", "family", "db"]].isna().any().any()
             and not cn[["person", "family"]].isna().any().any()
             and not cn.duplicated(["person", "family"]).any(), "T1_ROSTER")
    ids = sorted(set(cn.person), key=lambda v: _sha("LQR-evidence|13|people:CHARLS|" + str(v)))
    groups = cn.groupby("person", sort=False).indices
    people = [(pid, np.asarray(groups[pid], dtype=np.intp)) for pid in ids]
    _require(all(ix.ndim == 1 and len(ix) in (1, 2) for _, ix in people), "T1_FORM_COUNT")
    rows = np.concatenate([ix for _, ix in people])
    _require(np.array_equal(np.sort(rows), np.arange(len(xq))), "T1_COVERAGE")
    return _backgrounds(tr, xt), [people[i:i + 4] for i in range(0, len(people), 4)]


def compute(block, xq, bg, offset, predict):
    """Return person and form contributions and their respective path endpoints."""
    xq, bg = _matrix(xq), _matrix(bg)
    offset = np.asarray(offset)
    _require(bg.shape == (32, 58) and offset.shape == (2,) and np.isfinite(offset).all(),
             "T1_PATH_PARAMETERS")
    _require(1 <= len(block) <= 4 and len({pid for pid, _ in block}) == len(block), "T1_BLOCK")
    pieces, plans, seen = [], [], set()
    for pid, ix in block:
        ix = np.asarray(ix)
        _require(ix.ndim == 1 and ix.dtype.kind in "iu" and len(ix) in (1, 2)
                 and (ix >= 0).all() and (ix < len(xq)).all()
                 and (ix[1:] > ix[:-1]).all() and seen.isdisjoint(ix), "T1_POSITIONS")
        seen.update(ix)
        x = xq[ix]
        seed = int.from_bytes(_sha(f"13|{pid}")[:8], "big")
        rng = np.random.default_rng(seed)
        donors = rng.choice(len(bg), 2, replace=False)
        for donor in donors:
            perm = rng.permutation(x.shape[1])
            for order in (perm, perm[::-1]):
                states = np.broadcast_to(bg[donor], (len(x[0]) + 1, *x.shape)).copy()
                for i, k in enumerate(order):
                    states[i + 1:, :, k] = x[:, k]
                pieces.append(states.reshape(-1, x.shape[1]))
                plans.append((pid, *x.shape, order))
    query = np.concatenate(pieces)
    _require(query.shape == (len(seen) * 4 * 59, 58), "T1_PATH_SHAPE")
    pp = _probabilities(predict(query), len(query))
    res, pos = {}, 0
    for pid, n, d, order in plans:
        q = pp[pos:pos + (d + 1) * n].reshape(d + 1, n, 3)
        pos += (d + 1) * n
        cp = softmax(np.log(np.clip(q.mean(axis=1), 1e-8, 1)) + np.r_[0, offset], axis=-1)[..., 2]
        row = q[:, :, 2]
        indiv = np.empty(d)
        indiv[order] = np.diff(cp)
        form = np.empty((n, d))
        form[:, order] = np.diff(row, axis=0).T
        res.setdefault(pid, []).append((indiv, form, cp[0], cp[-1], row[0], row[-1]))
    _require(pos == len(pp) and len(res) == len(block), "T1_PATH_COUNT")
    out = {}
    for pid, paths in res.items():
        _require(len(paths) == 4, "T1_PATHS_PER_PERSON")
        a, b, lo, hi, lrow, hrow = [np.mean(g, axis=0) for g in zip(*paths)]
        _require(abs(a.sum() - (hi - lo)) < 1e-8
                 and np.max(np.abs(b.sum(axis=1) - (hrow - lrow))) < 1e-8, "T1_ADDITIVITY")
        out[pid] = (a, b, float(lo), float(hi), lrow, hrow)
    return out
