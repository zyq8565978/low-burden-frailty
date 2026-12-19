"""Five representative forms only. Input records and SHAP vectors never leave this process."""
import math
import re

FORMS = dict(HRS='conscientiousness', ELSA='swls', MHAS='swls',
             SHARE='casp_realisation', CHARLS='cesd_somatic_after_FI')
SEVEN = frozenset(('asinmiss','extreme','logresvar','mdistance','gnorm','lz','u3'))
MODES = ('full','sample128','sample64','sample32')
EDGES = (-100,-10,-5,-2,-1,-0.5,0,0.5,1,2,5,10,100)
COMMON = ('source','questionnaire','mode','stratum','level','people_band')
SCHEMAS = {
    'C9_shap.csv':COMMON+('feature','feature_group','mean_absolute_SHAP_pp','mean_signed_SHAP_pp',
                           'share_all','share_current_seven','observation_status','observed_band','input_available_band'),
    'C9_shap_density.csv':('source','questionnaire','mode','feature','lower_pp','upper_pp','people_band'),
    'C9_shap_coverage.csv':COMMON+('eligible_band','result','performance_reference','full_form_unobserved_features',
                                   'unknown_observation_features'),
}
REF = 'C9_auc.csv (frozen evaluation; not recalculated)'
OBS = {'not_observed_on_full_form','not_observed_in_explained_stratum','observed_input',
       'original_observation_unknown'}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def band(n):
    return '0' if n==0 else '1-9' if n<10 else '10-99' if n<100 else f'{n//100*100}-{n//100*100+99}'

def feature_group(n):
    if n in SEVEN: return 'current_LQR'
    if n in {'age','sex','education','language'}: return 'background'
    if n in {'hypertension','diabetes','cancer','lung','heart','stroke','arthritis'}: return 'disease'
    if n in {'hx_available','hx_gap_months'} or any(n=='hx_'+b+'_'+f for b in
                ('casp_pleasure','casp_realisation','ces_enjoy','ces_going','friends_support','swls','shared',
                 'cn_affect','cn_somatic') for f in SEVEN): return 'history'
    return None

def summarize(scores,q,ix,selected,phi,names,current,disease,history,forms,mode,xq):
    import numpy as np
    import pandas as pd
    ix,sel=np.asarray(ix,int),np.asarray(selected,int)
    v=np.asarray(phi,dtype=np.float64)
    names=list(names)
    require(forms==FORMS and mode in MODES and set(current)==SEVEN,'scope mismatch')
    require(len(set(names))==len(names) and SEVEN<=set(names) and np.isfinite(v).all()
            and v.shape==(len(sel),len(names)) and np.shape(xq)==(len(q),len(names)), 'SHAP geometry')
    require(np.array_equal(scores[['person','family','household']].to_numpy(),
                           q[['person','family','household']].to_numpy()),'roster mismatch')
    require(set(sel)<=set(ix) and len(set(sel))==len(sel) and len(set(ix))==len(ix)
            and min(ix)>=0 and max(ix)<len(q) and q.iloc[ix].person.is_unique, 'eligible/selected roster mismatch')
    require(scores.iloc[ix].y.isin([0,1,2]).all() and set(q.iloc[ix].db)==set(forms),'missing label/source')
    result={k:[] for k in SCHEMAS}
    rank,density,cov=result.values()
    for db,form in forms.items():
        eligible=ix[q.iloc[ix].db.eq(db).to_numpy()]
        selected_index=np.flatnonzero(q.iloc[sel].db.eq(db).to_numpy())
        size=len(eligible) if mode=='full' else min(len(eligible),int(mode[6:]))
        require(len(selected_index)==size and size>0,'incorrect source coverage')
        chosen=sel[selected_index]
        # Eligible and sampled groups have identical stratum definitions; retain unsupported strata in coverage only.
        def levels(pos):
            f=scores.iloc[pos]
            return dict(age=pd.cut(f.age,[49,64,74,84,np.inf],labels=['50-64','65-74','75-84','85+']),
                        sex_code=f.sex,education_code=f.education)
        full_levels,chosen_levels=levels(eligible),levels(chosen)
        panels=[('all','all',len(eligible),np.ones(len(chosen),bool))]
        for typ,full in full_levels.items():
            for val in sorted(full.dropna().unique()):
                panels.append((typ,str(val),int((full==val).sum()),(chosen_levels[typ]==val).to_numpy()))
        # Distinguish recorded questionnaire features from engineered/missingness columns.
        raw={n:q.iloc[eligible][n].notna().any() for n in names if n in q.columns}
        x=np.asarray(xq)[chosen]
        for typ,level,n_eligible,mask in panels:
            pos=chosen[mask]
            y=scores.iloc[pos].y.eq(2).to_numpy()
            ok=y.sum()>=10 and (~y).sum()>=10
            common=dict(source=db,questionnaire=form,mode=mode,stratum=typ,level=level,people_band=band(len(y)))
            cov.append(dict(**common,eligible_band=band(n_eligible),result='estimated' if ok else 'support_not_releasable',
                            performance_reference=REF,full_form_unobserved_features=';'.join(n for n in names if n in raw and not raw[n]) if typ=='all' else '',
                            unknown_observation_features=';'.join(n for n in names if n not in raw) if typ=='all' else ''))
            if not ok: continue
            vals=v[selected_index[mask]]; a=np.mean(np.abs(vals),axis=0); signed=np.mean(vals,axis=0)
            total=float(a.sum()); rc=sum(a[j] for j,n in enumerate(names) if n in SEVEN)
            for j,n in enumerate(names):
                if typ!='all' and n not in SEVEN: continue
                observed=int(q.iloc[pos][n].notna().sum()) if n in raw else None
                obs=('original_observation_unknown' if n not in raw else 'not_observed_on_full_form' if not raw[n]
                     else 'not_observed_in_explained_stratum' if not observed else 'observed_input')
                group='current_LQR' if n in SEVEN else 'history' if n in history else 'disease' if n in disease else 'background'
                rank.append(dict(**common,feature=n,feature_group=group,mean_absolute_SHAP_pp=round(100*a[j],4),
                                 mean_signed_SHAP_pp=round(100*signed[j],4),share_all=round(a[j]/total,4) if total else None,
                                 share_current_seven=round(a[j]/rc,4) if rc and n in SEVEN else None,
                                 observation_status=obs,observed_band=band(observed) if observed is not None else '',
                                 input_available_band=band(int(pd.notna(x[mask,j]).sum()))))
                if typ=='all' and n in SEVEN:
                    counts,_=np.histogram(100*vals[:,j],bins=EDGES)
                    for lo,hi,num in zip(EDGES[:-1],EDGES[1:],counts):
                        if num>=10:
                            density.append(dict(source=db,questionnaire=form,mode=mode,feature=n,lower_pp=lo,upper_pp=hi,people_band=band(num)))
    validate(result,forms,mode)
    return result

def valid_band(s):
    s=str(s)
    if s in {'0','1-9','10-99'}: return True
    parts=s.split('-')
    return len(parts)==2 and all(p.isdigit() for p in parts) and int(parts[0])>=100 and int(parts[0])%100==0 and int(parts[1])==int(parts[0])+99

def validate(tables,forms,mode):
    require(forms==FORMS and mode in MODES and set(tables)==set(SCHEMAS),'unexpected table set/scope')
    cov,seen,dseen={},set(),set()
    def key(r): return (r['source'],r['stratum'],r['level'])
    for file,rows in tables.items():
        for r in rows:
            require(set(r)==set(SCHEMAS[file]) and r['source'] in forms and r['questionnaire']==forms[r['source']]
                    and r['mode']==mode and valid_band(r['people_band']),'unexpected fields/scope')
            if 'stratum' in r:
                t,l=r['stratum'],str(r['level'])
                require((t=='all' and l=='all') or (t=='age' and l in {'50-64','65-74','75-84','85+'})
                        or (t in {'sex_code','education_code'} and re.fullmatch(r'[0-9]{1,2}(?:\.0)?',l)),'unexpected stratum')
            if file=='C9_shap_coverage.csv':
                require(valid_band(r['eligible_band']) and r['result'] in {'estimated','support_not_releasable'}
                        and r['performance_reference']==REF and key(r) not in cov,'invalid coverage')
                if r['result']=='estimated': require(r['people_band'] not in {'0','1-9'},'small group')
                for fld in ('full_form_unobserved_features','unknown_observation_features'):
                    require(isinstance(r[fld],str) and (not r[fld] or (r['stratum']=='all' and
                            all(feature_group(n) for n in r[fld].split(';')))),'unknown full-form coverage label')
                cov[key(r)]=(r['result'],r['people_band'])
            elif file=='C9_shap.csv':
                n,g=r['feature'],r['feature_group']
                require(g is not None and feature_group(n)==g and (r['stratum']=='all' or n in SEVEN),'unknown feature group')
                ob=r['observation_status']; require(ob in OBS and valid_band(r['input_available_band'])
                        and ((ob=='original_observation_unknown' and r['observed_band']=='') or (ob!='original_observation_unknown' and valid_band(r['observed_band'])))
                        and (not ob.startswith('not_observed') or r['observed_band']=='0'),'invalid observation coverage')
                a,s=float(r['mean_absolute_SHAP_pp']),float(r['mean_signed_SHAP_pp'])
                require(math.isfinite(a) and math.isfinite(s) and 0<=a<=100 and abs(s)<=a+0.00011, 'invalid SHAP summary')
                for field in ('share_all','share_current_seven'):
                    val=r[field]
                    require(val is None or val=='' or 0<=float(val)<=1,'invalid feature share')
                require((key(r),n) not in seen,'duplicate feature'); seen.add((key(r),n))
            else:
                pair=float(r['lower_pp']),float(r['upper_pp'])
                dkey=(r['source'],r['feature'],pair)
                require(pair in set(zip(EDGES,EDGES[1:])) and r['feature'] in SEVEN and r['people_band'] not in {'0','1-9'}
                        and dkey not in dseen,'unsafe density cell'); dseen.add(dkey)
    require(all((s,'all','all') in cov for s in forms),'missing source coverage')
    for k,(status,_) in cov.items():
        have={n for p,n in seen if p==k}
        require(SEVEN<=have if status=='estimated' else not have,'inconsistent coverage and estimates')
    require(all(key(r) in cov and cov[key(r)]==('estimated',r['people_band']) for r in tables['C9_shap.csv']),'rank outside supported panel')
    require(all(cov[(db,'all','all')][0]=='estimated' for db,n,p in dseen),'density outside supported panel')

def allowed_diagnostics(reports):
    """Fail closed; names, slots, raw scores, matrix values, paths and arbitrary errors are never accepted."""
    number=lambda x:type(x) in (float,int) and math.isfinite(x) and x>=0
    integer=lambda x:type(x) is int and x>=0
    output={}
    nr={'full_vs_archive','path_vs_full','path_vs_archive','anchor_repeat','path_additivity','additivity'}
    suffix=('_repeat_gap','_peer_gap','_swapped_slot_gap','_legacy_path_gap')
    ctx={'original_repeat_vs_full','original_slot_vs_full'}|{i+j for i in ('endpoint','intermediate') for j in suffix}
    for part,obj in reports.items():
        require(isinstance(obj,dict),'unexpected diagnostic type')
        if part=='freeze':
            targets=dict(fit_id='aux_BDR_de908ef0f445e790b5176d00',ensemble=32,temperature=.8,class_index=2)
            require(all(k in targets and v==targets[k] for k,v in obj.items()),'unrecognized freeze')
        elif part=='numerical':
            for k,v in obj.items():
                require(k in nr and isinstance(v,dict) and set(v)=={'maximum','failed','checked'} and
                        number(v['maximum']) and integer(v['checked']) and integer(v['failed'])
                        and v['failed']<=v['checked'],'unknown numerical diagnostic')
        elif part=='context':
            for k,v in obj.items():
                require((k in ctx and number(v) and v<=1) or (k=='native_batch_width' and integer(v))
                        or (k=='compact_used' and v is False) or (k in {'genuine_intermediate_available','includes_legacy_verified_blocks',
                                                                       'all_explained_blocks_legacy'} and type(v) is bool),
                        'unknown context diagnostic')
        elif part=='timing':
            for k,v in obj.items():
                if k=='native_by_width':
                    for width,x in v.items():
                        require(re.fullmatch('[1-9][0-9]{0,5}',str(width)) and isinstance(x,dict) and
                                set(x)=={'warmed_median_seconds','fastest_seconds','successful_calls'} and
                                all(number(a) for a in x.values()) and integer(x['successful_calls']),'unknown batch timing')
                else:
                    require((k in {'p','successful_native_calls'} and integer(v)) or
                            (k in {'elapsed_seconds','full_optimistic_hours','full_conservative_hours',
                                   'minimum_optimistic_hours','minimum_conservative_hours','mean_unique_states'} and number(v)),
                            'unknown timing diagnostic')
        elif part=='execution':
            for k,v in obj.items():
                require((k=='stop_stage' and v in {'RESTORING_FROZEN_BDR','CAPTURING_ORIGINAL_BATCHES','CHECKING_CONTEXT',
                                                   'ESTIMATING_BUDGET','TIMING_STRICT_PREFIX','EXPLAINING_FROZEN_ROSTER',
                                                   'VERIFYING_AGGREGATES','CHECKING_FROZEN_INPUTS'}) or
                        (k=='reason' and v in {'COMPLETED','ESTIMATED_OVER_BUDGET','WALL_CLOCK_BUDGET','NUMERICAL_CHECK',
                                              'OTHER_VERIFICATION','TECHNICAL_FAILURE'}) or
                        (k=='cumulative_active_seconds' and number(v) and v<=14400) or
                        (k=='r1_check' and v in {'MASKED_ENDPOINT','PAD_COMPOSITION','NATIVE_ANCHOR'}) or
                        (k=='failed_check' and isinstance(v,str) and (v=='NOT_APPLICABLE' or
                          re.fullmatch(r'CHECK_AT_(ENTRY|ENGINE|GUARD|TABLES)_L[0-9]{1,4}',v))),'unknown execution diagnostic')
        else: raise ValueError('unexpected diagnostic section')
        output[part]=obj
    return output
