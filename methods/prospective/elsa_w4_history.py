"""W4 history for W5 prediction, without reading W6 FI or learning from outcomes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from overseas_frame import frame,cd,pd,np,HERE,save_csv,band
from measurement import reference_role
from native_v2 import Reader,paired_clock
from forms_v2 import forms,ncat
from represent_v2 import MET,bat,apply_bat,latest_values

def build():
    q=frame('ELSA',baseline_only=True);house=cd.idstr(q['base'][q['hh']]);has=house.notna()&~house.str.fullmatch(r'|-[0-9]+',na=False)
    if (q['inc']&~has).any():raise ValueError('Unknown early household')
    role=reference_role('ELSA:'+house)&has
    ref=house.index[role&q['measurement_reference_eligibility']];target=house.index[q['inc']&~role]
    if len(ref.intersection(target)) or set(house.loc[ref]) & set(house.loc[target]):raise ValueError('Measurement overlap')
    s=[d for d in forms() if d['db']=='ELSA'];r=Reader('ELSA');t0=r.time(5);dt=paired_clock(r.time(4),t0)
    records=[];past={};gaps={}
    for cur in (d for d in s if d['w']==5):
        b=cur['b'];prev=next(d for d in s if d['w']==4 and d['b']==b)
        if any(prev[j]!=cur[j] for j in ('items','reverse','layout','mode','gate')):raise ValueError('Not a repeated early instrument: '+b)
        obs=r.get(cur);rr=obs.loc[obs.index.isin(ref)];model,_=bat(rr,ncat(cur))
        now=apply_bat(model,obs,target);prior=apply_bat(model,r.get(prev),target)
        # Final W4 Core Phase 2 had already been deposited by August 2010. An archival month is only
        # an upper bound, not a person's questionnaire return date. Face-to-face items use their own wave dates.
        gap=dt.where(t0.gt(2010*12+8)) if prev['mode']=='self-completion' else dt
        pa,_,_,g,_=latest_values(now,[(prior,gap)],None);past[b]=pd.DataFrame(pa,index=target,columns=MET);gaps[b]=pd.Series(g,index=target)
        if (np.isfinite(g)&(g<=0)).any():raise ValueError('Ill-ordered history')
        n=int(np.isfinite(g).sum())
        for j,k in enumerate(MET):records.append(dict(source='ELSA',history='W4',baseline='W5',form=b,mode=prev['mode'],metric=k,reference_people=band(len(rr)),outside_reference_with_baseline_original=band(len(target)),prior_block_available=band(n),metric_available=band(np.isfinite(pa[:,j]).sum()),median_gap_core_months=float(np.nanmedian(g)) if n>=10 else None,upper_bound_for_postal='2010-08 (archived core phase 2)' if prev['mode']=='self-completion' else 'not needed; in-interview item'))
    return records,past,gaps

if __name__=='__main__':
    rows,_,_=build();save_csv(HERE/'ELSA_W4_history_for_W5.csv',rows);print('ELSA: actual W4-to-W5 history; aggregate counts only. No later FI or model predictions.',flush=True)
