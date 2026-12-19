"""Explicit FI30 scoring; unknown items never contribute either a zero or a denominator."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ITEMS=('dress bath eat bed toilet money medicine groceries cooking walk stairs stoop '
       'lift coin reach srh hypertension diabetes cancer lung heart stroke arthritis '
       'bmi depressed lonely sleep immediate delayed date').split()
def score(x):
    if list(x.columns)!=ITEMS: raise ValueError('Exactly the specified 30 ordered components are required')
    a=x.to_numpy(dtype='float64')
    if np.isinf(a).any() or np.any((a<0)|(a>1)): raise ValueError('Nonmissing deficits must be in [0,1]')
    k=np.isfinite(a).sum(1); sums=np.nansum(a,axis=1)
    fi=np.divide(sums,k,out=np.full(len(a),np.nan),where=k>=27)
    # Compare the sum to the unrounded threshold times the real denominator.
    cl=np.where(k>=27,(sums>=0.1*k-1e-12).astype(int)+(sums>=0.2*k-1e-12).astype(int),np.nan)
    return pd.DataFrame(dict(known=k,deficits=sums,fi=fi,stage=cl),index=x.index)

def conditional_prefrail(probs):
    probs=np.asarray(probs,float);d=probs[:,0]+probs[:,1]
    return np.divide(probs[:,1],d,out=np.full(len(d),.5),where=d>0)

def reference_role(households):
    import hashlib
    return households.map(lambda h: int.from_bytes(hashlib.sha256(('LQR-FI-V3-target13|'+str(h)).encode()).digest()[:8],'big')/2**64 < .2)
