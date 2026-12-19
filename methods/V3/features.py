"""Family-isolated questionnaire features; no FI values enter any reference fit."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[env]='2'
import sys,time,hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from measurement import ROOT,reference_role
from private_cache import get,put,crypt
from cohort_data import isolate
from bindings import scales,WAVE
from lqr import Battery,COLS
from missing_types import KIND
ELIG=['HRS','ELSA','CHARLS','SHARE','MHAS']
O=ROOT/'outputs';PR=ROOT/'private'
def save_csv(frame,name):pd.DataFrame(frame).to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
def roles(a):
    ref=reference_role(a.household)
    if ((~a.household_observed)&a.joint).any():raise ValueError('Missing household grouping in eligible source')
    labels=pd.Series('not analytic',index=a.index)
    labels[ref&a.age.ge(50)]='unlabelled reference';labels[ref&a.age.lt(50)]='overlap with reference household'
    labels[~ref&a.joint&a.age.lt(50)]='age extrapolation'
    m=~ref&a.joint&a.age.ge(50);t=a.loc[m]
    ia,ic=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=13).split(np.zeros(len(t)),t.stage,t.household))
    labels.loc[t.index[ia]]='train';labels.loc[t.index[ic]]='calibrate'
    groups=[set(a.loc[labels.eq(r),'household']) for r in ('unlabelled reference','train','calibrate')]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise ValueError('Cross-role household')
    return labels
def raw_ok(a,s):
    return np.isin(a[['m_'+k for k in s['items']]], [KIND['observed'],KIND['ordinary_item_blank'],KIND['unknown'],KIND['refusal']]).all(axis=1)
def run(db):
    import pickle
    isolate();assert db in ELIG
    a=get('analysis_'+db);a['role']=roles(a)
    rs=a.role.eq('unlabelled reference');ps=a.role.isin(['train','calibrate','age extrapolation'])
    tab=[];diagn=[];cv=[];info=[];allframes=[]
    for s in scales(db):
        st=time.monotonic();fam=s['family'];valid=a['form_'+fam];r=a.loc[rs&valid];t=a.loc[ps&valid]
        fields=s['items'];k=s['K'];path=PR/('parameters_'+db+'_'+fam+'.dpapi')
        # No outcome, country, demographics, or future visits are passed to Battery.
        R=r[fields].to_numpy(float);ids=r.person.to_numpy();allowed=raw_ok(r,s)
        spec=hashlib.sha256((ROOT/'src/lqr.py').read_bytes()+(ROOT/'src/features.py').read_bytes()+repr(s).encode()+pd.util.hash_pandas_object(r[['person']+fields],index=False).values.tobytes()+allowed.tobytes()).hexdigest()
        obj=pickle.loads(crypt(path.read_bytes(),True)) if path.is_file() else {}
        if obj.get('signature')==spec:b=obj['model']
        else:
            b=Battery().fit(R,k,ids,allowed);tmp=path.with_suffix('.new');tmp.write_bytes(crypt(pickle.dumps(dict(signature=spec,model=b),protocol=5)));tmp.replace(path)
        frame=t[['person','household','role']].copy();frame['db']=db;frame['family']=fam;frame['n_items']=len(fields)
        X=t[fields].to_numpy(float);F=[];Y=[];al=raw_ok(t,s)
        for start in range(0,len(X),1950):
            stop=start+1950;f,y=b.transform(X[start:stop],t.person.iloc[start:stop].to_numpy(),al[start:stop]);F.append(f);Y.append(y)
        f=np.vstack(F);y=np.vstack(Y);nn=np.isfinite(X).sum(1);frame['n_valid']=nn
        frame[COLS]=f;frame['content']=np.nanmean(X,axis=1)/(k-1)
        for j in range(len(fields)):frame['item'+str(j+1)]=X[:,j]/(k-1)
        assert np.array_equal(X[np.isfinite(X)],y[np.isfinite(X)])
        assert np.all((y[np.isfinite(y)]>=0)&(y[np.isfinite(y)]<k)) and np.isnan(y[~al][~np.isfinite(X[~al])]).all()
        assert (frame.asinmiss.to_numpy()==np.arcsin(np.sqrt(1-nn/len(fields)))).all()
        frame['raw_g']=np.exp(f[:,4])-.1;frame['raw_lz']=-f[:,5];frame['raw_u3']=np.exp(f[:,6])-.1
        allframes.append(frame);info.append((len(fields),-len(r),fam))
        for j,col in enumerate(COLS):
            bvalid=np.isfinite(f[:,j]);num=f[bvalid,j]
            cv.append(dict(cohort=db,wave=WAVE[db],form=fam,metric=col,recipients=len(t),usable=int(bvalid.sum()),unavailable=int((~bvalid).sum()),
                           mean=float(num.mean()) if len(num) else None,sd=float(num.std()) if len(num) else None,
                           reference_households=r.household.nunique(),normal_fit_valid=b.normal[5],factor_fit_valid=b.normal[6],nrm_valid=b.nrm['ok'],grm_valid=b.grm['ok']))
        for j,field in enumerate(fields):
            added=~np.isfinite(X[:,j])&np.isfinite(y[:,j])
            diagn.append(dict(cohort=db,wave=WAVE[db],form=fam,field=field,n_reference=len(r),complete_donors=len(b.donors),rows_scored=len(t),
                              raw_missing=int((~np.isfinite(X[:,j])).sum()),hotdeck_filled=int(added.sum()),mean_before=np.nanmean(X[:,j]),mean_after=np.nanmean(y[:,j]),outside_range=0,changed_observed=0,method='Complete independent reference donors; nearest observed L1; fixed tie hash; no FI'))
        tab.append(dict(cohort=db,family=fam,n_reference=len(r),n_candidates=len(t),nrm_ok=b.nrm['ok'],nrm_grad=b.nrm['gradient'],grm_ok=b.grm['ok'],grm_grad=b.grm['gradient'],fiml_ok=b.normal[5],factor_ok=b.normal[6],seconds=round(time.monotonic()-st,2)))
        print(db,fam,'reference/scored',len(r),len(t),'IRT fits',b.nrm['ok'],b.grm['ok'],flush=True)
    long=pd.concat(allframes,ignore_index=True);short=min(info)[2];long['short_form']=long.family.eq(short)
    people=a.loc[ps,['person','household','role','db','age','sex','education','language','country','sample_role','known','fi','stage','nonmental','multiple_conditions','weight','n_forms','n_answers']].copy()
    assert set(long.person)==set(people.person) and people.person.is_unique
    put('features_'+db,long);put('people_'+db,people)
    save_csv(tab,'psychometric_'+db);save_csv(cv,'lqr_coverage_'+db);save_csv(diagn,'imputation_'+db)
    save_csv([dict(cohort=db,role=v,people=len(g),households=g.household.nunique(),short_form=short,questionnaires=int(g.n_forms.sum())) for v,g in a.groupby('role')],'roles_'+db)
if __name__=='__main__':
    for db in sys.argv[1:]:run(db)
