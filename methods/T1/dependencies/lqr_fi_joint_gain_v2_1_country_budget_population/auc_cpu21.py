"""CPU-only household-weighted AUROC. Input is the already frozen draw matrix; no RNG or I/O."""
import numpy as np

WORKERS=4

def paired_auc(y,p,g,W,pool=None):
    """Return the point estimate followed by every draw in its original order.

    For each positive score, credit every negative below it and half of ties.
    A prefix sum of negative weights gives both bounds. This is the same
    weighted Mann–Whitney calculation as gain_eval.auc, including ties.
    """
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('illegal probability')
    neg=np.flatnonzero(y==0);pos=np.flatnonzero(y==1)
    neg=neg[np.argsort(p[neg],kind='stable')];pos=pos[np.argsort(p[pos],kind='stable')]
    pn,pp=p[neg],p[pos];gn,gp=g[neg],g[pos]
    lo=np.searchsorted(pn,pp,side='left');hi=np.searchsorted(pn,pp,side='right')
    tied=not np.array_equal(lo,hi)
    def block(weights):
        result=np.empty(len(weights))
        # Bound per-thread scratch space; never copy the entire bootstrap matrix.
        for start in range(0,len(weights),12):
            w=weights[start:start+12];wp=np.take(w,gp,axis=1)
            cn=np.empty((len(w),1+len(gn)),dtype=np.int64);cn[:,0]=0
            np.cumsum(np.take(w,gn,axis=1),axis=1,dtype=np.int64,out=cn[:,1:])
            lower=np.take(cn,lo,axis=1);credit=lower+np.take(cn,hi,axis=1) if tied else lower
            score=np.einsum('ij,ij->i',wp,credit,dtype=np.int64)
            pairs=wp.sum(axis=1,dtype=np.int64)*cn[:,-1]*(2 if tied else 1)
            result[start:start+len(w)]=np.divide(score,pairs,where=pairs!=0,out=np.full(len(w),np.nan))
        return result
    if pool is None:return block(W)
    return np.concatenate(list(pool.map(block,np.array_split(W,min(WORKERS,len(W))))))
