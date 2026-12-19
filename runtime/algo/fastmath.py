"""Raw frailty probability / permutation Monte Carlo only; no files, labels, fitting or GPU setup.

Packed evaluation is admissible only after the caller's batch-layout pilot. The
fixed evaluation is an actual pointwise function: one target always occupies
slot zero of the same array of training anchors (including a singleton option).
Two training donors x a frozen permutation and its reverse; not exact Shapley.
"""
from hashlib import sha256
from math import ceil
import numpy as np

TOL, ADD = 1.e-4, 1.e-8


class ParityError(ValueError):
    """Only scalar check diagnostics are retained; never attach row values/IDs."""
    def __init__(self, check, maximum):
        self.check = check
        self.maximum = float(maximum)
        super().__init__(check)


def check(ok, name):
    if not ok:
        raise ValueError(name)


def matrix(x):
    a = np.asarray(x)
    check(a.ndim == 2 and a.shape[1] and a.dtype.kind == 'f' and not np.isinf(a).any(), 'BAD_MATRIX')
    return a


def score_rows(predict, X, width, anchors, scheme='packed', reverse=False):
    x, a = matrix(X), matrix(anchors)
    check(x.shape[1] == a.shape[1] and x.dtype == a.dtype and len(a)>0, 'TRAIN_ANCHOR_LAYOUT')
    check(isinstance(width,(int,np.integer)) and int(width)>0 and scheme in ('fixed','packed'), 'BAD_LAYOUT')
    n = len(x); out = np.empty(n, dtype=np.float64)
    order = np.arange(n)
    if reverse and scheme=='packed':
        order = np.roll(order[::-1], 1)
    cap = 1 if scheme=='fixed' else width
    slots = np.arange(cap)
    if reverse and scheme=='packed':
        slots = np.roll(slots, max(1, width//2))
    pads = a[np.arange(width) % len(a)]
    for k in range(0,n,cap):
        idx = order[k:k+cap]; pos = slots[:len(idx)]
        batch = pads.copy(); batch[pos] = x[idx]
        r = np.asarray(predict(batch),dtype=np.float64)
        if r.shape == (width,3):
            check(np.isfinite(r).all() and (r>=0).all() and (r<=1).all() and
                  np.allclose(r.sum(1),1,rtol=0,atol=1e-5), 'INVALID_CLASS_PROBABILITIES')
            r = r[:,2]
        check(r.shape==(width,) and np.isfinite(r).all() and (r>=0).all() and (r<=1).all(),'INVALID_FRAIL_PROBABILITY')
        out[idx] = r[pos]
    return out


def _paths(row, person, bg, cols):
    bg = matrix(bg); row = np.asarray(row); cols = np.asarray(cols)
    check(row.shape==(bg.shape[1],) and bg.shape[0]==2 and bg.dtype==row.dtype and not np.isinf(row).any(),
          'INVALID_CONFIGURED_BACKGROUND')
    check(cols.ndim==1 and cols.dtype.kind in 'iu' and len(cols) and len(np.unique(cols))==len(cols)
          and cols.min()>=0 and cols.max()<len(row),'INVALID_COLUMNS')
    for b in range(2):
        token = int.from_bytes(sha256(f'gao-shap|{person}|{b}'.encode()).digest()[:8],'little')
        perm = np.random.default_rng(token).permutation(len(cols))
        for steps in (perm, perm[::-1]):
            # Held-constant columns are always the person's own inputs.
            z = row.copy(); z[cols] = bg[b,cols]
            route = [z.tobytes()]
            for j in steps:
                z[cols[j]] = row[cols[j]]; route.append(z.tobytes())
            check(route[-1]==row.tobytes(),'PATH_TERMINAL_INPUT')
            yield steps, route


def _mid(route):
    # Nearest distinct genuine hybrid to the middle, ignoring unchanged steps.
    return next((route[k] for k in sorted(range(1,len(route)-1),key=lambda j:abs(2*j-len(route)+1))
                 if route[k] not in (route[0],route[-1])), None)


def probe_states(row, person, bg, cols):
    row=np.asarray(row); mids=[]
    for _, route in _paths(row,person,bg,cols):
        m=_mid(route)
        if m is not None and m not in mids: mids.append(m)
        if len(mids)==2: break
    return np.asarray([np.frombuffer(k,dtype=row.dtype) for k in mids],dtype=row.dtype).reshape(-1,len(row))


def _plan(X, ids, bg, cols):
    X=matrix(X); ids=list(ids)
    check(len(X)>0 and len(X)==len(ids) and len(set(ids))==len(ids),'ROSTER')
    unique={}; paths=[]; mids=[]
    for row, person in zip(X,ids):
        for steps, route in _paths(row,person,bg,cols):
            pos=np.array([unique.setdefault(k,len(unique)) for k in route],dtype=np.intp)
            mid=_mid(route)
            if mid is not None: mids.append(unique[mid])
            paths.append((steps,pos))
    arr=np.frombuffer(b''.join(unique),dtype=X.dtype).reshape(-1,X.shape[1])
    return arr,paths,np.array(mids,np.intp)


def _cost(n,pool,paths,mids,width,scheme):
    check(width>0 and scheme in ('fixed','packed'), 'BAD_LAYOUT')
    calls = (lambda n:n) if scheme=='fixed' else (lambda n:ceil(n/width))
    attempted=sum(len(pos) for _,pos in paths)
    return dict(native_calls=calls(len(pool))+4*calls(n)+calls(len(mids)),
                mask_states=attempted,unique_states=len(pool),cache_hits=attempted-len(pool),
                repeat_endpoint_rows=4*n,repeat_midpoint_rows=len(mids))


def work_rows(X, ids, bg, cols, width, scheme='packed'):
    pool,paths,mids=_plan(X,ids,bg,cols)
    return _cost(len(X),pool,paths,mids,width,scheme)


def explain_block(predict,X,ids,bg,cols,endpoint,*,archived=None,width=32,scheme='packed',anchors=None):
    x=matrix(X); n=len(x); endpoint=np.asarray(endpoint,dtype=np.float64)
    check(endpoint.shape==(n,) and np.isfinite(endpoint).all(),'INDEPENDENT_ENDPOINTS_REQUIRED')
    if archived is not None:
        archived=np.asarray(archived,dtype=np.float64)
        check(archived.shape==(n,) and np.isfinite(archived).all(),'ARCHIVE_REQUIRED')
    a=bg if anchors is None else anchors
    pool,paths,mids=_plan(x,ids,bg,cols)
    stats=_cost(n,pool,paths,mids,width,scheme)
    def guard(name,delta,lim,strict=False):
        d=float(np.max(np.abs(delta)))
        stats[name]=max(stats.get(name,0.),d)
        if not np.isfinite(d) or (d>=lim if strict else d>lim): raise ParityError(name,d)
    vals=score_rows(predict,pool,width,a,scheme)
    if len(mids):
        rep=score_rows(predict,pool[mids],width,a,scheme,reverse=True)
        guard('mid_repeat_max',rep-vals[mids],TOL)
    phi=np.zeros((n,len(cols)),np.float64); base=np.zeros(n); target=np.zeros(n)
    donor_phi=np.zeros((n,2,len(cols)),np.float64)
    for turn in range(4):
        # Four fresh independent calls (or batches of calls), never copied from
        # the comparison archive or the independently supplied endpoint scores.
        ends=score_rows(predict,x,width,a,scheme,reverse=bool(turn%2))
        guard('endpoint_repeat_max',ends-endpoint,TOL)
        if archived is not None:guard('endpoint_archive_max',ends-archived,TOL)
        for i,(steps,pos) in enumerate(paths[turn::4]):
            guard('pool_terminal_max',vals[pos[-1]]-ends[i],TOL)
            prob=vals[pos].copy()
            # All byte-equal terminal states on THIS path use the freshly scored
            # terminal. Never attribute a difference to a no-op feature update.
            prob[pos==pos[-1]]=ends[i]
            delta=np.diff(prob); guard('path_add_max',delta.sum()-(ends[i]-prob[0]),ADD,True)
            phi[i,steps]+=delta/4.; donor_phi[i,turn//2,steps]+=delta/2.
            base[i]+=prob[0]/4.;target[i]+=ends[i]/4.
    guard('additivity_max',phi.sum(1)-(target-base),ADD,True)
    check(np.max(np.abs(donor_phi.mean(axis=1)-phi))<ADD,'DONOR_AVERAGE_MISMATCH')
    return dict(phi=phi,donor_phi=donor_phi,base=base,target=target,stats=stats)
