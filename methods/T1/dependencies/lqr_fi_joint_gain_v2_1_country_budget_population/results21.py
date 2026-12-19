"""One locked external evaluation. Bootstrap weights and target keys are shared across competitors."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import pandas as pd
from gain_eval import auc,EQ,measures
from auc_cpu21 import WORKERS,paired_auc
from metrics import household_draws,summary
from rules21 import check,FORMS,SEEDS,band,health_description
from run_evidence import bind,read,sha

class Target:
    def __init__(self,frame,stage,pool=None,verify_first=False):
        p=frame[['person','household']].drop_duplicates().set_index('person',verify_integrity=True).sort_index()
        self.keys=frame.set_index(['person','family'],verify_integrity=True).sort_index().index
        self.people=p;self.y=stage.loc[p.index].eq(2).to_numpy(int)
        check(stage.loc[p.index].isin([0,1,2]).all() and set(self.keys.get_level_values(1))==set(FORMS),'target stage/forms differ')
        self.g=np.unique(p.household,return_inverse=True)[1].ravel();self.W=household_draws(p.household.nunique())
        self.W.setflags(write=False);self.pool=pool;self.verify_first=verify_first;self.verified_arrays=0
    def score(self,idx,x):
        k=self.people.index.get_indexer(idx);check((k>=0).all(),'unknown comparison participant')
        if len(k)<100 or np.unique(self.g[k]).size<10 or np.bincount(self.y[k],minlength=2).min()<10:return None
        y,g=self.y[k],self.g[k];out=paired_auc(y,x,g,self.W,self.pool)
        if self.verify_first:
            check(np.array_equal(out,auc(y,x,g,self.W),equal_nan=True),'parallel and frozen serial AUROC draws differ')
            self.verified_arrays+=1
        return out
    def read_scores(self,f):
        f=f.set_index(['person','family'],verify_integrity=True).loc[self.keys]
        check(self.keys.equals(f.index) and np.array_equal(f.household,self.people.loc[f.index.get_level_values(0)].household),'unmatched prediction rows or households')
        scores={}
        for form in FORMS:
            part=f.xs(form,level='family');v=self.score(part.index,part.raw_p2.to_numpy())
            if v is not None:scores[form]=v
        if set(FORMS)<=scores.keys():scores[EQ]=np.mean([scores[q] for q in FORMS],axis=0)
        by=f.groupby(level='person');p=by.raw_p2.mean()
        v=self.score(p.index,p.to_numpy())
        if v is not None:scores['person_mean_raw']=v
        if f.person_p2.notna().all():
            check(by.person_p2.nunique().eq(1).all(),'inconsistent calibrated person score')
            p=by.person_p2.first();v=self.score(p.index,p.to_numpy())
            if v is not None:scores['person_calibrated']=v
        else:check(f.person_p2.isna().all(),'partially calibrated predictions on target: not comparable')
        if self.verified_arrays:self.verify_first=False
        return scores

LAYERS=(*FORMS,EQ,'person_mean_raw','person_calibrated')
KEYS=('scenario','input','target','seed','budget','comparison_set','representation')
def keyed(x):return tuple(x[k] for k in KEYS)
def fields(x):return {k:x[k] for k in KEYS}
def compute_spec(arms,singles):
    """Never shrink a planned comparison when a model fails. Retain individually estimable arms."""
    if not set(('pooled',*singles))<=arms.keys() or len(singles)<2:return arms.copy()
    return measures(arms,singles)
def summarize_layers(st,bank):
    detail=[];overview=[];contrasts=[];systems={}
    avail={};all_arms={}
    for s in st.specs:
        k=keyed(s);singles=[a for a in s['arms'] if a!='pooled'];all_arms[k]=s['arms']
        for l in LAYERS:
            if s['seed'] and l=='person_calibrated':continue
            v={a:bank[(s['target'],r['digest'])][l] for a,r in s['arms'].items() if r['status']=='ok' and l in bank[(s['target'],r['digest'])]}
            avail[k,l]=(v,singles)
    # Average seed-specific *scores*, not probabilities. Do not drop a failed seed to improve the result.
    for k in list(all_arms):
        if k[3]!=SEEDS[0]:continue
        ka=k[:3]+('mean_of_three',)+k[4:];all_arms[ka]=all_arms[k]
        for l in (x for x in LAYERS if x!='person_calibrated'):
            matches=[avail[k[:3]+(j,)+k[4:],l] for j in SEEDS]
            names=matches[0][1];check(all(n==names for _,n in matches),'seed member sets changed')
            common=set.intersection(*[set(v) for v,_ in matches])
            avail[ka,l]=({a:np.mean([v[a] for v,_ in matches],axis=0) for a in common},names)
    for (k,layer),(v,singles) in avail.items():
        meta=dict(zip(KEYS,k));x=dict(**meta,layer=layer)
        rr=compute_spec(v,singles);systems[k,layer]=rr
        source_meta=all_arms[k];require=['pooled',*singles,'mean_single','best_single','delta','pooled_minus_best']
        for a in dict.fromkeys([*require,*rr]):
            value=summary(rr[a]) if a in rr else {}
            m=source_meta.get(a,{})
            if k[3]=='mean_of_three' and m:
                varying=[next(z['arms'][a] for z in st.specs if keyed(z)==k[:3]+(j,)+k[4:]) for j in SEEDS]
                nform='/'.join(band(t['train_rows']) for t in varying)
            else:nform=band(m['train_rows']) if m else ''
            detail.append(dict(**x,quantity=a,status='estimated' if a in rr else m.get('status','incomplete_matched_comparison') if m.get('status')!='ok' else 'layer_not_estimable',
                train_people_band=band(m['train_people']) if m else '',train_form_rows_band=nform,
                actual_labels_if_exact_design=m.get('budget_labels',''),**value))
        top=max((a for a in singles if a in rr),key=lambda a:rr[a][0],default='')
        row=dict(**x,comparison_units=len(singles),strongest_unit=top if 'delta' in rr else '',status='estimated' if 'delta' in rr else 'not_all_prespecified_arms_estimable')
        for n in ('pooled','mean_single','delta','best_single','pooled_minus_best'):
            if n in rr:
                q=summary(rr[n]);row.update({n:q['estimate'],n+'_lo':q['lower95'],n+'_hi':q['upper95']})
        if 'delta' in rr:
            row.update(reaches_008=bool(rr['delta'][0]>=.08),reaches_010=bool(rr['delta'][0]>=.10))
        overview.append(row)
    for (k,l),rr in systems.items():
        is_country=k[0].startswith('A_country')
        if k[2]!='MM' or 'delta' not in rr:continue
        basekey=('A0_databases',k[1],'MM',0,0,'full','H0')
        if k==basekey:continue
        bb=systems.get((basekey,l),{})
        if 'delta' not in bb:continue
        dp=rr['pooled']-bb['pooled'];ds=rr['mean_single']-bb['mean_single'];dd=rr['delta']-bb['delta']
        check(np.allclose(dd,dp-ds,atol=1e-12,equal_nan=True),'paired gain decomposition mismatch')
        for name,val in [('change_pooled',dp),('change_single_mean',ds),('change_delta',dd),('pooled_minus_old_SHARE',rr['pooled']-bb['SHARE']),('pooled_minus_old_best_source',rr['pooled']-bb['best_single'])]:
            contrasts.append(dict(**dict(zip(KEYS,k)),layer=l,reference='original full four-source MM / same China people',quantity=name,comparison_units_changed=is_country,**summary(val)))
    return detail,overview,contrasts

def evaluate(st):
    proof=[dict(**fields(s),arms={a:{k:r.get(k) for k in ('status','digest','train_people','train_rows','cal_people','budget_labels')} for a,r in s['arms'].items()}) for s in st.specs]
    p=st.job/'all_predictions_sealed.json'
    bind(p,dict(lock=st.lock,country=sha(st.job/'country_lock.json'),plans=proof))
    paths={r['digest']:Path(r['path']) for s in st.specs for r in s['arms'].values() if r['status']=='ok'}
    check(all(sha(f)==k for k,f in paths.items()) and read(p)['plans']==proof,'sealed predictions changed before evaluation')
    st.mark('ALL_PREDICTIONS_SEALED_EVALUATING_CHARLS',planned_comparisons=len(proof),distinct_prediction_files=len(paths),cpu_bootstrap_threads=WORKERS)
    from private_cache import get
    stage=get('people_CHARLS',columns=['person','stage']).set_index('person',verify_integrity=True).stage
    bank={};start_score=perf_counter()
    # The licensed main thread alone reads/decrypts files. Workers see only
    # numeric arrays in this same process, after all external predictions are sealed.
    with ThreadPoolExecutor(max_workers=WORKERS,thread_name_prefix='paired-auroc') as pool:
        targets={k:Target(f,stage,pool,verify_first=True) for k,f in st.sets.items()}
        for s in st.specs:
            for r in s['arms'].values():
                if r['status']!='ok':continue
                k=(s['target'],r['digest'])
                if k not in bank:bank[k]=targets[k[0]].read_scores(st.h.get_private(paths[k[1]]))
    scoring_wall=perf_counter()-start_score
    for pop,d in [('general',st.all),('MM',st.mm)]:
        for role,g in d.groupby('role'):
            yy=st.h.labels(g.person.unique(),list(st.h.DEVS));st.desc+=health_description(g,yy,st.h,pop+' development '+role)
    for pop,z in st.sets.items():st.desc+=health_description(z,stage,st.h,pop+' China evaluation')
    detail,summary_rows,contrasts=summarize_layers(st,bank)
    for model,expect in [('BR',(.744,.721,.023)),('BDR',(.805,.783,.022))]:
        row=next(v for v in summary_rows if (v['scenario'],v['representation'],v['layer'],v['input'])==('A0_databases','H0',EQ,model))
        check(all(abs(row[n]-val)<.000501 for n,val in zip(('pooled','mean_single','delta'),expect)),'historical source result not reproduced')
    return detail,summary_rows,contrasts,dict(external_seal=sha(p),paired_household_draws=1000,cpu_bootstrap_threads=WORKERS,gpu_model_concurrency=1,
              serial_reference_arrays_checked_first_available_model={k:t.verified_arrays for k,t in targets.items()},
              sealed_read_and_scoring_wall_seconds=round(scoring_wall,2),uniform_prediction_seal_before_external_labels=True,
              expected_old_primary_reproduced=True,China_general_and_MM_nested=bool(set(st.cnmm.person)<=set(st.cn.person)),source_states=st.mapping_issues)
