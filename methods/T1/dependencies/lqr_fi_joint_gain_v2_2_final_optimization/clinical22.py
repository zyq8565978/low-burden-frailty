"""Clinical estimands. China outcomes are accepted only by post-seal scoring, never by fitting/threshold selection."""
import gc,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from design22 import need,SOURCES
TOL=(5,10,15,20,25);CAP=(200,300,500)
def freeze_tolerances(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,float);need(y.any() and np.isfinite(p).all(),'invalid development cutoff inputs')
    return {str(t):float(np.quantile(p[y],t/100,method='lower')) for t in TOL}
def capacity(p,ids,k):
    n=len(ids);order=sorted(range(n),key=lambda i:(-p[i],hashlib.sha256(('v22|capacity|'+str(ids[i])).encode()).digest()))
    a=np.zeros(n,bool);a[order[:int(np.floor(n*k/1000+.5))]]=True;return a
def groups(g):
    yield 'all',np.ones(len(g),bool)
    age=pd.to_numeric(g.age,errors='coerce');sex=pd.to_numeric(g.sex,errors='coerce');edu=pd.to_numeric(g.education,errors='coerce')
    for k,v in [('age 50-64',age.between(50,64.9999)),('age 65+',age.ge(65)),('sex male',sex.eq(1)),('sex female',sex.eq(2)),*[(f'education {i}',edu.eq(i)) for i in (1,2,3)]]:
        yield k,v.to_numpy()
def clinical(b,stage):
    from rules21 import band
    from metrics import safe_cells,paired_safe,threshold_mask,T,calibration
    from run_evidence import sha
    out=[];h=b.fit.h;perf=[];metricrows=[]
    def add(task,meta,**kw):out.append(dict(module=task,**meta,**kw))
    def pred(m,frame):
        if m['status']!='ok':return None
        f=Path(m['path']);need(sha(f)==m['digest'],'clinical prediction hash')
        z=h.get_private(f);need(z.set_index(['person','family'],verify_integrity=True).index.sort_values().equals(frame.set_index(['person','family'],verify_integrity=True).index.sort_values()),'clinical roster')
        by=z.groupby('person');p=by.person_p2.first().sort_index()
        if p.isna().any():return None
        need(by.person_p2.nunique().eq(1).all(),'non-unique calibrated probability');return p
    def score(pp,y,meta):
        a,reason=calibration(y,logit(np.clip(pp,1e-6,1-1e-6)),np.ones(len(y)))
        for k,v in zip(('binary Brier','calibration in the large','joint calibration intercept','joint calibration slope'),[np.mean((pp-y)**2),*a]):
            metricrows.append(dict(**meta,metric=k,estimate=round(float(v),4) if np.isfinite(v) else None,status=reason if k.startswith('joint') else 'estimated'))
    for src in ('CHARLS',*SOURCES):
        frame=b.cn if src=='CHARLS' else b.dev[(b.dev.db==src)&(b.dev.role=='calibrate')]
        g=frame.drop_duplicates('person').set_index('person').sort_index();idx=g.index
        y=(stage if src=='CHARLS' else b.y).loc[idx].eq(2).to_numpy(int)
        if src=='CHARLS':
            for (i,alg),m in b.alg.items():
                pp=pred(m,frame)
                if pp is not None:score(pp.loc[idx].to_numpy(),y,dict(source=src,input=i,algorithm=alg,layer='person_calibrated'))
        for i in ('BR','BDR'):
            base=i.replace('R','');saved={}
            for j in (base,i):
                m=b.clin[src,j];pp=pred(m,frame);meta=dict(source=src,input=j,layer='person_calibrated')
                if pp is None:
                    add('status',meta,status='development-calibrated probabilities unavailable');continue
                x=pp.loc[idx].to_numpy();saved[j]=x
                if src!='CHARLS':score(x,y,dict(**meta,algorithm='TabPFN'))
                for name,ix in groups(g):
                    if ix.sum()>=100 and np.bincount(y[ix],minlength=2).min()>=10:
                        add('subgroup',meta,subgroup=name,people_band=band(int(ix.sum())),auc=round(roc_auc_score(y[ix],x[ix]),3))
                # Ten equal-width bins. Suppressing invalid small bins does not move or merge their members.
                bins=np.minimum((x*10).astype(int),9)
                for k in range(10):
                    v=bins==k;cnt=np.bincount(y[v],minlength=2)
                    allowed=v.sum()>=10 and safe_cells(cnt)
                    add('calibration_bin',meta,bin=k+1,people_band=band(int(v.sum())),predicted=round(float(x[v].mean()),3) if allowed else None,
                        observed=round(float(y[v].mean()),3) if allowed else None,status='estimated' if allowed else 'empty or disclosure-limited')
                for k,keep in enumerate(threshold_mask(y,x)):
                    if not keep:continue
                    t=T[k];a=x>=t;prev=float(y.mean());odds=t/(1-t);tp=np.mean(a*y);fp=np.mean(a*(1-y));nb=tp-odds*fp
                    add('DCA',meta,threshold=round(float(t),2),net_benefit=round(nb,4),standardized_net_benefit=round(nb/prev,4),
                        all_net_benefit=round(prev-(1-prev)*odds,4),all_standardized=round((prev-(1-prev)*odds)/prev,4),none_net_benefit=0.)
                for t in TOL:
                    if not m['cuts']:continue
                    cut=m['cuts'][str(t)];call=x>=cut
                    tn,fp,fn,tp=np.bincount(2*y+call,minlength=4)
                    ok=safe_cells(np.array([tn,fp,fn,tp]))
                    add('miss_tolerance',meta,development_tolerance=t,threshold=round(cut,4),status='estimated' if ok else 'disclosure-limited',
                        achieved_missed_fraction=round(fn/(fn+tp),3) if ok else None,false_positive_fraction=round(fp/(tn+fp),3) if ok else None,
                        referral_fraction=round(call.mean(),3) if ok else None)
            if set(saved)!={i,base}:continue
            for k in CAP:
                ab,am=[capacity(saved[j],idx,k) for j in (base,i)]
                for j,a in [(base,ab),(i,am)]:
                    tn,fp,fn,tp=np.bincount(2*y+a,minlength=4);ok=safe_cells(np.array([tn,fp,fn,tp]))
                    gain=int(np.sum(y*(am.astype(int)-ab.astype(int))))
                    add('capacity',dict(source=src,input=j,layer='person_calibrated'),slots_per_1000=k,status='estimated' if ok else 'disclosure-limited',
                        eligible_band=band(len(y)),referred_band=band(int(a.sum())),detected_band=band(int(tp)),missed_band=band(int(fn)),
                        referred_per_1000=round(a.mean()*1000,1) if ok else None,detected_per_1000=round(tp/len(y)*1000,1) if ok else None,
                        missed_per_1000=round(fn/len(y)*1000,1) if ok else None,change_detected_per_1000=(round(1000*gain/len(y),1) if j==i and ok and paired_safe(y,am,ab) else None))
    return out,metricrows

def feature_group(k,h):
    if k in h.B:return 'demographic/language'
    if k in h.D:return 'known diseases'
    if k in h.R:return 'current original response'
    if k.startswith('cx_'):return 'current common questionnaire'
    if k=='hx_available':return 'history availability'
    if k=='hx_gap_months':return 'interview interval'
    if k.startswith('dx_'):return 'within-block historical change'
    return 'historical response level'
def explanations(b):
    from explain import paths,backgrounds
    from flows import stable_ids
    from fit22 import matrix
    from rules21 import band
    from run_evidence import sha,read,bind
    results=[];issues=[];h=b.fit.h
    for i in ('BDR','BR'):
        m=b.alg[i,'TabPFN']
        if m['status']!='ok' or m.get('offset') is None:issues.append(dict(input=i,status='no verified calibrated final TabPFN'));continue
        tr=b.dev[b.dev.role.eq('train')].reset_index(drop=True);ca=b.dev[b.dev.role.eq('calibrate')].reset_index(drop=True);cn=b.cn.reset_index(drop=True)
        try:
            prob,cls,live=b.fit.run(tr,cn,i,b.final,b.y,live=True,context='explainer replay '+i)
            xo=live['xq'];fn=live['predict'];base=live['train']
            xs,_,_,_=matrix(h,base,[ca],i,b.final,True);xc=xs[1];del xs
            off=m['offset'];mu=h.means(cn,prob);cal=pd.Series(h.cal_apply(mu.to_numpy(),off)[:,2],index=mu.index)
            sealed=h.get_private(Path(m['path']));need(sha(Path(m['path']))==m['digest'] and np.max(abs(prob[:,2]-sealed.raw_p2))<=1e-4 and np.max(abs(sealed.person.map(cal)-sealed.person_p2))<=1e-4,'explanation replay not same target')
            bg=backgrounds(base,live['xt']);names=live['names'];records=[]
            for src in ('CHARLS',*SOURCES):
                z,X=(cn,xo) if src=='CHARLS' else (ca,xc);use=z[z.db.eq(src)];ids=stable_ids(use.person,'people:'+src)[:128];at=use.groupby('person',sort=False).groups
                b.fit.mark('SHAP_FINAL_CALIBRATED_PERSON',input=i,source=src,planned_blocks=int(np.ceil(len(ids)/4)))
                for start in range(0,len(ids),4):
                    pick=ids[start:start+4];key=f'shap_{i}_{src}_{start}';f=b.fit.pr/(key+'.dpapi');rc=f.with_suffix('.json')
                    if rc.exists():
                        memo=read(rc);need(sha(f)==memo['sha'] and m['digest']==memo['model'] and memo['features']==names,'explanation checkpoint mismatch');data=h.get_private(f)
                    else:
                        examples=[(pid,X[np.asarray(at[pid],int)]) for pid in pick];vv=paths(fn,examples,bg,off,13,donors=2);part=[]
                        for pid,x in examples:
                            phi=vv[pid][0];row=use.loc[at[pid][0],['person','age','sex','education']].to_dict()
                            part.append(dict(row,phi=phi.tolist(),observed=np.isfinite(x).any(0).tolist()))
                        data=pd.DataFrame(part);h.put_private(f,data);bind(rc,dict(sha=sha(f),model=m['digest'],features=names))
                    records.append(data.assign(db=src))
            allrec=pd.concat(records,ignore_index=True)
            for src,z in allrec.groupby('db',sort=False):
                for sub,ix in groups(z):
                    v=z[ix];n=len(v)
                    if n<10:
                        issues.append(dict(input=i,source=src,stratum=sub,status='below disclosure threshold'));continue
                    phi=np.stack(v.phi).astype(float);obs=np.stack(v.observed).astype(bool)
                    groupset=[feature_group(k,h) for k in names];rr=[]
                    for j,k in enumerate(names):
                        rr.append(dict(kind='feature',feature=k,component=groupset[j],mean_abs=float(np.mean(abs(phi[:,j]))),
                             observed_people_band=band(int(obs[:,j].sum())),all_missing_on_explained_sample=bool(not obs[:,j].any())))
                    ranks={r['feature']:j+1 for j,r in enumerate(sorted([r for r in rr if r['component']=='current original response'],key=lambda t:-t['mean_abs']))}
                    for group in dict.fromkeys(groupset):
                        js=[j for j,g in enumerate(groupset) if g==group];rr.append(dict(kind='group signed sum',feature=group,component=group,mean_abs=float(np.mean(abs(phi[:,js].sum(1))))))
                    for r in rr:results.append(dict(r,mean_abs=round(r['mean_abs'],5),input=i,source=src,stratum=sub,people_band=band(n),rank_within_current_LQR=ranks.get(r['feature']),layer='development-calibrated individual p(frail)'))
            del live,fn,bg,xo,xc;gc.collect()
        except (ArithmeticError,RuntimeError,MemoryError) as e:
            issues.append(dict(input=i,status='explanation failed',reason=type(e).__name__))
    return results,issues
