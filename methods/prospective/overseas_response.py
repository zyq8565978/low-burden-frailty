"""Score early-original forms without terminal FI access. Only individual-source approved jobs are callable."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from overseas_frame import frame,pd,np,cd,EARLY,save_csv,HERE,band
from measurement import reference_role
from lqr import Battery,COLS
from native_v2 import Reader,paired_clock
from represent_v2 import bat,apply_bat,latest_values
from forms_v2 import forms,ncat

def run(db):
    if db not in ('HRS','ELSA','SHARE'):raise ValueError('No operator-restricted source in this entry')
    z=frame(db,baseline_only=True);hh=cd.idstr(z['base'][z['hh']]);validhh=hh.notna()&~hh.str.fullmatch(r'|-[0-9]+',na=False)
    if (z['inc']&~validhh).any():raise ValueError('Missing household key among eligible incumbents')
    household=db+':'+hh;reference=reference_role(household)&validhh
    refs=household.index[z['measurement_reference_eligibility']&reference];ids=household.index[z['inc']&~reference]
    if set(household.loc[refs])&set(household.loc[ids]) or len(refs.intersection(ids)):raise ValueError('Crossing measurement roles')
    facts=[]
    for s in z['specs']:
        fam=s['family'];x=z['raw'][fam];allowed=z['donor_ok'][fam]
        r=x.loc[x.index.isin(refs)];t=x.loc[x.index.isin(ids)]
        if len(r)<30 or r.dropna().shape[0]<30:raise ValueError('Insufficient measurement reference for an original instrument')
        model=Battery().fit(r.to_numpy(),s['K'],r.index.to_numpy(),allowed.loc[r.index].to_numpy())
        results=[]
        for start in range(0,len(t),1500):
            q=t.iloc[start:start+1500];arr=q.to_numpy();sco,filled=model.transform(arr,q.index.to_numpy(),allowed.loc[q.index].to_numpy())
            if np.isinf(sco).any() or not np.array_equal(arr[np.isfinite(arr)],filled[np.isfinite(arr)]):raise ValueError('Invalid scoring')
            results.append(sco)
        counts=np.isfinite(np.concatenate(results)).sum(axis=0) if results else [0]*7
        for k,n in zip(COLS,counts):
            facts.append(dict(source=db,wave=EARLY[db],block=fam,timing='baseline original R',metric=k,ref_band=band(len(r)),target_band=band(len(t)),scored_band=band(n),nrm_valid=bool(model.nrm['ok']),grm_valid=bool(model.grm['ok']),normal_valid=bool(model.normal[5]),factor_valid=bool(model.normal[6])))
    # SHARE W4/W5 AC questions were asked in the dated interview. Fully matched, not a proxy based on a similar score.
    if db=='SHARE':
        ss=[s for s in forms() if s['db']==db];clock=Reader(db);m=paired_clock(clock.time(4),clock.time(5))
        for b in [s for s in ss if s['w']==5]:
            h=next(s for s in ss if s['w']==4 and s['b']==b['b'])
            if (h['items'],h['layout'],h['reverse'])!=(b['items'],b['layout'],b['reverse']):raise ValueError('Different past instrument')
            rx=clock.get(b);rr=rx.loc[rx.index.isin(refs)];model,_=bat(rr,ncat(b))
            now=apply_bat(model,rx,ids);past=apply_bat(model,clock.get(h),ids)
            prev,_,_,gap,_=latest_values(now,[(past,m)],None);counts=np.isfinite(prev).sum(axis=0)
            if (gap[np.isfinite(gap)]<=0).any():raise ValueError('Historical gap is not strictly prior')
            for k,n in zip(COLS,counts):
                facts.append(dict(source=db,wave=5,block=b['b'],timing='W4 prior to W5',metric=k,ref_band=band(len(rr)),target_band=band(len(ids)),scored_band=band(n),nrm_valid=bool(model.nrm['ok']),grm_valid=bool(model.grm['ok']),normal_valid=bool(model.normal[5]),factor_valid=bool(model.normal[6])))
    save_csv(HERE/(db+'_early_response_measurement.csv'),facts)
    print(db,'early measurement computed; no subsequent classes, predictions or individual outputs',flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
