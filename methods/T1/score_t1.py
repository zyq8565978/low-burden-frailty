"""Evaluation of sealed predictions. Public files contain only approved aggregates."""
import hashlib,json,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import T,safe_cells,paired_safe,threshold_mask,metrics,summary
from rules21 import band
from results21 import Target,compute_spec
from gain_eval import EQ
from clinical22 import capacity,feature_group,TOL,CAP
from run_evidence import bind,read,check,sha

def cutrows(info,m,p,y):
    rows=[]
    for t,c in (m.get('cuts') or {}).items():
        a=p>=c;tn,fp,fn,tp=np.bincount(2*y+a,minlength=4)
        if safe_cells(np.array([tn,fp,fn,tp])):
            rows.append(dict(type='development_miss_tolerance',input=info,level=float(t),threshold=round(c,4),achieved_miss=round(fn/(fn+tp),3),false_positive_rate=round(fp/(tn+fp),3),referred_fraction=round(float(a.mean()),3)))
    return rows
def evaluate(b,stage):
    out={k:[] for k in ('country','algorithms','paired','clinical','calibration')}; cache={}
    with ThreadPoolExecutor(4) as pool:
        tg=Target(b.cn,stage,pool=pool,verify_first=True);idx=tg.people.index;y=tg.y;groups=tg.g;W=tg.W
        def vals(m):
            key=m['digest']
            if key not in cache:cache[key]=tg.read_scores(b.bound(m))
            return cache[key]
        def add(tab,kind,q,arr,**kw):
            out[tab].append(dict(measure=kind,layer=q,**kw,**summary(arr)))
        for info,arms in b.arms.items():
            scores={s:vals(m) for s,m in arms.items()}
            for layer in dict.fromkeys(l for v in scores.values() for l in v):
                bank={s:v[layer] for s,v in scores.items() if layer in v}
                for s,r in compute_spec(bank,b.units).items():add('country',s,layer,r,input=info)
        people={};briers={}
        for (i,a),m in b.algs.items():
            vs=vals(m)
            for layer,v in vs.items():add('algorithms','AUROC',layer,v,input=i,algorithm=a)
            p=b.bound(m).groupby('person').person_p2.first().reindex(idx)
            if p.isna().any():continue
            p=p.to_numpy();people[i,a]=p
            things,reason,_=metrics(y,p,groups,W,with_cal=True);briers[i,a]=things['binary_Brier']
            for k,v in things.items():
                if k!='frail_AUROC':add('algorithms',k,'person_calibrated',v,input=i,algorithm=a)
            if reason!='ok':b.issues.append(dict(module='joint calibration',input=i,algorithm=a,status=reason))
            if a!='TabPFN':continue
            for binid in range(10):
                v=np.minimum((10*p).astype(int),9)==binid;cnt=np.bincount(y[v],minlength=2)
                ok=v.sum()>=10 and safe_cells(cnt)
                out['calibration'].append(dict(input=i,bin=binid+1,people_band=band(int(v.sum())),predicted=round(float(p[v].mean()),4) if ok else None,observed=round(float(y[v].mean()),4) if ok else None,status='estimated' if ok else 'empty/disclosure-limited'))
            for keep,t in zip(threshold_mask(y,p),T):
                if not keep:continue
                call=p>=t;odds=t/(1-t);prev=y.mean()
                out['clinical'].append(dict(input=i,type='DCA',level=round(t,2),net_benefit=round(np.mean(call*y)-odds*np.mean(call*(1-y)),4),assess_all=round(prev-(1-prev)*odds,4),assess_none=0))
            out['clinical'].extend(cutrows(i,m,p,y))
        def diff(name,m,n):
            x,z=vals(m),vals(n)
            for l in x.keys()&z.keys():add('paired',name,l,x[l]-z[l])
        for i in ('BR','BDR'):
            base=i.replace('R','');f=b.algs.get((i,'TabPFN'))
            if not f:continue
            for a in ('CatBoost','LightGBM','XGBoost'):
                other=b.algs.get((i,a))
                if other:
                    diff(i+' TabPFN minus '+a,f,other)
                    if (i,'TabPFN') in briers and (i,a) in briers:add('paired',i+' TabPFN minus '+a+' Brier','person_calibrated',briers[i,'TabPFN']-briers[i,a])
            diff(i+' history versus current only',f,b.plans['A_country_matched',i,'H0',0]['pooled'])
            if (base,'TabPFN') not in b.algs:continue
            diff(i+' minus '+base,f,b.algs[base,'TabPFN'])
            if not all((j,'TabPFN') in people for j in (i,base)):continue
            for k in CAP:
                model,ref=[capacity(people[j,'TabPFN'],idx,k) for j in (i,base)]
                gain=1000*(np.mean(model*y)-np.mean(ref*y))
                for j,ind in [(base,ref),(i,model)]:
                    tn,fp,fn,tp=np.bincount(2*y+ind,minlength=4)
                    if safe_cells(np.array([tn,fp,fn,tp])):
                        out['clinical'].append(dict(input=j,type='capacity',level=k,detected_per_1000=round(1000*tp/len(y),1),missed_per_1000=round(1000*fn/len(y),1),change_detected_per_1000=round(gain,1) if j==i and paired_safe(y,model,ref) else None))
    return out
def explain(b,m,predict,xt,xq,names,mark):
    from flows import stable_ids
    from explain import backgrounds,paths
    bg=backgrounds(b.tr,xt);ids=stable_ids(b.cn.person,'people:CHARLS')[:128];check(len(ids)==128,'fixed explanation subset unavailable')
    g=b.cn.groupby('person',sort=False).indices;features=[];form_features={};observed=[]
    for start in range(0,len(ids),4):
        mark('EXPLAINING_PRIMARY',block=start//4+1,total=32);f=b.pr/f'shap_{start}.dpapi';meta=f.with_suffix('.json');pick=ids[start:start+4]
        if meta.exists():
            memo=read(meta);check(sha(f)==memo['sha'] and memo['lock']==b.lock and memo['model']==m['digest'] and memo['features']==names,'explanation signature');z=b.h.get_private(f)
        else:
            ex=[(pid,xq[g[pid]]) for pid in pick];v=paths(predict,ex,bg,m['offset'],13,donors=2)
            z=pd.DataFrame([dict(person=pid,phi=v[pid][0].tolist(),forms=b.cn.iloc[g[pid]].family.tolist(),form_phi=v[pid][1].tolist(),obs=np.isfinite(x).any(0).tolist()) for pid,x in ex])
            b.h.put_private(f,z);bind(meta,dict(sha=sha(f),lock=b.lock,model=m['digest'],features=names))
        check(z.person.tolist()==list(pick),'explanation sample mismatch')
        features.extend(z.phi);observed.extend(z.obs)
        for fam,ph in zip(z.forms,z.form_phi):
            for name,arr in zip(fam,ph):form_features.setdefault(name,[]).append(arr)
    rows=[];groups=[feature_group(k,b.h) for k in names]
    for level,vals in [('person_calibrated',features),*form_features.items()]:
        v=np.asarray(vals);check(np.isfinite(v).all(),'nonfinite attribution')
        for j,k in enumerate(names):
            rows.append(dict(input='BDR',level=level,kind='feature',feature=k,group=groups[j],mean_abs=round(float(abs(v[:,j]).mean()),5),n_band=band(len(v)),observed_people_band=band(int(np.array(observed)[:,j].sum())) if level=='person_calibrated' else ''))
        for group in dict.fromkeys(groups):
            js=[j for j,gg in enumerate(groups) if gg==group]
            rows.append(dict(input='BDR',level=level,kind='group_signed_sum',feature=group,group=group,mean_abs=round(float(abs(v[:,js].sum(1)).mean()),5),n_band=band(len(v))))
    return rows
def package(job,tables,lock,safename):
    names={'country','algorithms','paired','clinical','calibration','explanations','issues','analytic_sample'}
    check(set(tables)<=names and names-{'explanations'}<=set(tables),'unlisted output')
    review=job/'review';raw={}
    for k in sorted(tables):
        v=pd.DataFrame(tables[k]);check(not {'person','household','family','probs','path','offset','phi','form_phi'}.intersection(v.columns),'row-level output forbidden')
        if len(v):check(not v.select_dtypes(include='number').isin([np.inf,-np.inf]).any().any(),'nonfinite aggregate')
        raw[k+'.csv']=v.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
    raw['release_scope.json']=json.dumps(dict(lock=lock,unit='approved aggregated results only',partial=bool(tables['issues']),n_issues=len(tables['issues'])),sort_keys=True).encode()
    raw['MANIFEST_SHA256.json']=json.dumps({p:hashlib.sha256(v).hexdigest() for p,v in raw.items()},sort_keys=True).encode()
    for p,data in raw.items():(review/p).write_bytes(data)
    zp=job/safename
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for p,v in raw.items():z.writestr(p,v)
    with zipfile.ZipFile(zp) as z:check(z.testzip() is None and set(z.namelist())==set(raw),'bad aggregate archive')
    bind(job/'complete.json',dict(lock=lock,package=sha(zp)))
