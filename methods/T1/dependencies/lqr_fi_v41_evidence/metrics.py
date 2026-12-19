"""Numerical evaluation only; no filesystem, training, or participant-data interfaces."""
from collections import Counter
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit

T = np.arange(1, 91) / 100
LAND = (10, 20, 30, 50, 70)
def household_draws(h):
    rng=np.random.default_rng(130021)
    return np.vstack([np.ones(h,dtype=np.int16)]+[np.bincount(rng.integers(h,size=h),minlength=h).astype(np.int16) for _ in range(1000)])

def calibration(y,x,w):
    """Unpenalised weighted binomial log-likelihood. Separation is a data property."""
    j=w>0;y=y[j];x=x[j];w=w[j].astype(float);w/=w.sum()
    if not (np.any(y==1) and np.any(y==0)):
        return (np.nan,np.nan,np.nan),'one outcome class'
    a0=brentq(lambda a:w@(expit(a+x)-y),-80,80,xtol=1e-12)
    m=w@x;s=np.sqrt(w@((x-m)**2))
    if s<1e-13:return (a0,np.nan,np.nan),'constant predicted logit'
    if np.min(x[y==1])>=np.max(x[y==0]) or np.max(x[y==1])<=np.min(x[y==0]):
        return (a0,np.nan,np.nan),'complete or quasi separation'
    u=(x-m)/s
    def terms(v):
        e=v[0]+v[1]*u;pr=expit(e);res=w*(pr-y);vv=w*pr*(1-pr)
        return w@(np.logaddexp(0,e)-y*e),np.array([res.sum(),res@u]),np.array([[vv.sum(),vv@u],[vv@u,vv@(u*u)]])
    v=np.array([logit(w@y),0.])
    for _ in range(65):
        f,g,H=terms(v)
        if max(abs(g))<3e-10:break
        try:step=np.linalg.solve(H,g)
        except np.linalg.LinAlgError:break
        a=1.
        while a>2**-24 and terms(v-a*step)[0]>f-1e-4*a*(step@g)+2e-15:a*=.5
        if a<=2**-24:break
        v-=a*step
    if max(abs(terms(v)[1]))>2e-8:
        fit=minimize(lambda z:terms(z)[:2],v,jac=True,method='BFGS',options={'gtol':2e-10,'maxiter':250})
        v=fit.x
    f,g,H=terms(v)
    if not np.isfinite(v).all() or max(abs(g))>2e-8 or np.linalg.eigvalsh(H)[0]<=0:
        return (a0,np.nan,np.nan),'no finite, score-verified optimum'
    return (a0,v[0]-v[1]*m/s,v[1]/s),'ok'

def summary(v,step=.001):
    v=np.asarray(v);r=v[1:];ok=np.isfinite(r);n=int(ok.sum())
    lo,hi=np.percentile(r[ok],[2.5,97.5]) if n>=900 else (np.nan,np.nan)
    def fmt(x):return round(round(float(x)/step)*step,5) if np.isfinite(x) else None
    return dict(estimate=fmt(v[0]),lower95=fmt(lo),upper95=fmt(hi),valid=n)

def metrics(y,p,c,W,with_cal=True):
    r=np.unique(p,return_inverse=True)[1].ravel();x=logit(np.clip(p,1e-6,1-1e-6))
    if not np.isfinite(p).all() or not np.isin(y,[0,1]).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid sealed probabilities/outcomes')
    out=[];states=Counter();point=None;nr=int(r.max())+1
    for i,wh in enumerate(W):
        w=wh[c].astype(float);wp=np.bincount(r,weights=w*y,minlength=nr);wn=np.bincount(r,weights=w*(1-y),minlength=nr)
        den=wp.sum()*wn.sum();auc=wp@(np.cumsum(wn)-.5*wn)/den if den else np.nan
        z,st=calibration(y,x,w) if with_cal else ((np.nan,)*3,'not requested')
        if i:states[st]+=1
        else:point=st
        out.append([auc,(w@((p-y)**2))/w.sum(),*z])
    return dict(zip(('frail_AUROC','binary_Brier','calibration_in_large','calibration_joint_intercept','calibration_slope'),np.array(out).T)),point,dict(states)

def safe_cells(v):return not np.any((v>0)&(v<10))
def threshold_mask(y,p):
    """Keep planned landmarks first; protect sparse bins between released thresholds."""
    count=np.array([[np.sum((p>=t)&(y==u)) for u in (0,1)] for t in T])
    total=np.bincount(y,minlength=2)
    chosen={-1:total,90:np.zeros(2,int)}
    for k in dict.fromkeys([x-1 for x in LAND]+list(range(len(T)))):
        l=max(v for v in chosen if v<k);r=min(v for v in chosen if v>k)
        if safe_cells(chosen[l]-count[k]) and safe_cells(count[k]-chosen[r]):chosen[k]=count[k]
    return np.array([i in chosen for i in range(len(T))])

def paired_safe(y,a,b):
    d=a!=b
    return safe_cells(np.bincount((2*y[d]+a[d].astype(int)),minlength=4))

def curve(y,p,c,W):
    h=W.shape[1];n=W@np.bincount(c,minlength=h).astype(float);cases=W@np.bincount(c,weights=y,minlength=h);pre=cases/n
    out={}
    for k,t in enumerate(T):
        a=p>=t
        tp=(W@np.bincount(c,weights=y*a,minlength=h))/n
        fp=(W@np.bincount(c,weights=(1-y)*a,minlength=h))/n
        nb=tp-fp*t/(1-t)
        out[k]={'NB':nb,'standardized_NB':np.divide(nb,pre,out=np.full_like(nb,np.nan),where=pre>0),
                'referred_per1000':1000*(tp+fp),'detected_per1000':1000*tp,'missed_per1000':1000*(pre-tp)}
    return out
