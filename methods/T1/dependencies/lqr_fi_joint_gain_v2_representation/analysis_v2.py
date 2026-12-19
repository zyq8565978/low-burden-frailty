"""Matched development folds; terminal, sealed China comparison. Private execution by the operator."""
import gc,hashlib,json,time
import numpy as np
import pandas as pd
from contexts import select_people
from fit_gain import calibrated
from gain_eval import SOURCES,FORMS,EQ,evaluate,measures,packed,eligible,decompose
from run_evidence import check,bind,read,write,sha,SITE

PREFIX={'H0':(), 'H1':('cx_',),'H2':('cx_',),'T1':('hx_',),'T2':('hx_','dx_'),'T3':('hx_','dx_','sx_'),'P1':('prof_',),'F_COMMON':('common_',)}
def new_cols(df,c):
    groups=PREFIX.get(c,())
    if '+' in c:groups=tuple(dict.fromkeys(x for v in c.split('+') for x in PREFIX[v]))
    return sorted(k for k in df if groups and k.startswith(groups))
def permute(df,cols):
    # Every auxiliary column is person-constant on the original rows. Preserve complete NA masks and each person's repeated rows.
    ret=df.copy();z=ret.drop_duplicates('person').set_index('person')
    if not cols:return ret
    ma=pd.util.hash_pandas_object(z[cols].notna(),index=False)
    for _,g in z.groupby([z.db,z.role,ma],sort=True):
        ids=sorted(g.index,key=lambda p:hashlib.sha256(('neg13|'+p).encode()).digest())
        if len(ids)>1:z.loc[ids,cols]=g.loc[ids[1:]+ids[:1],cols].to_numpy()
    ret[cols]=z.loc[ret.person,cols].to_numpy()
    if not np.array_equal(ret[cols].isna(),df[cols].isna()):raise ValueError('Missingness pattern changed in negative control')
    return ret
def mat(h,tr,qs,info,c):
    data=info.replace('R','') if 'H1' in c.split('+') or c=='F_COMMON' else info
    xs,cat,prep=h.matrices(tr,qs,data,True)
    cols=[k for k in new_cols(tr,c) if tr[k].nunique(dropna=True)>1 or (tr[k].notna().any() and tr[k].isna().any())]
    return [np.column_stack((x,z.reindex(columns=cols).to_numpy(float))) if cols else x for x,z in zip(xs,[tr,*qs])],cat,cols
def member_frame(q,p):
    return q[['person','household','family']].assign(raw_p2=p,person_p2=pd.Series(p,index=q.index).groupby(q.person).transform('mean').to_numpy())
def held_forms(q):return sorted(q.family.unique())
def metrics(q,preds,y,held,ci=False,person=False):
    out=evaluate(q,preds,y,held_forms(q),held,ci,person)
    return {layer:measures(vals,[s for s in preds if s!='pooled']) for layer,vals in out.items()}
def ensure_all_points(r):return all(t in r for t in SOURCES)
def macro(r):return {k:float(np.mean([r[t][k][0] for t in SOURCES])) for k in ('pooled','mean_single','delta','best_single','pooled_minus_best')}
def qualifies(base,new,confirm):
    if not ensure_all_points(base) or not ensure_all_points(new):return False
    if not eligible(macro(base),macro(new)):return False
    return not confirm or sum(new[t]['delta'][0]>base[t]['delta'][0] for t in SOURCES)>=3

class Runner:
    def __init__(self,h,job,lock,conf,mark,dev,cn,blocks):
        self.h=h;self.job=job;self.pr=job/'private';self.lock=lock;self.conf=conf;self.mark=mark;self.dev=dev;self.cn=cn;self.blocks=blocks
        self.y=h.labels(dev.loc[dev.role.eq('train'),'person'].unique(),SOURCES)
        self.reg=[];self.devrows=[];self.extrows=[];self.dec=[];self.scores={};self.base_sub={};self.private_feats={}
    def fit(self,tr,q,info,c,n,phase,held,arm):
        from core41 import factory
        from predict import unique_predict
        from local_models import torch
        check(tr.role.eq('train').all() and set(tr.person).isdisjoint(q.person) and set(tr.household).isdisjoint(q.household),'role crossing')
        check(not tr.duplicated(['person','family']).any() and not q.duplicated(['person','family']).any(),'duplicate personal instrument')
        self.mark('DEVELOPMENT_FIT' if held!='CHARLS' else 'FROZEN_EXTERNAL_PREDICTION',phase=phase,candidate=c,target=held,arm=arm)
        xtq,cats,cols=mat(self.h,tr,[q],info,c);xt,xq=xtq
        lab=tr.person.map(self.y);check(lab.notna().all(),'training stage or roster incompatible')
        if len(q)==0 or set(lab)!={0,1,2}:raise ArithmeticError('missing evaluation rows or a frozen training class')
        conf=dict(self.conf[info],n_estimators=n)
        keys=['person','household','family'];sign=hashlib.sha256(json.dumps([self.lock,c,info,conf,cols,cats,self.h.frame_hash(tr[keys]),self.h.frame_hash(q[keys])],sort_keys=True).encode())
        for arr in (xt,xq,lab.to_numpy(dtype=np.int8)):sign.update(np.ascontiguousarray(arr).tobytes())
        token=sign.hexdigest();p=self.pr/('pred_'+token+'.dpapi');receipt=p.with_suffix('.json')
        if receipt.exists():
            check(read(receipt)['sha']==sha(p),'prediction checkpoint mismatch');return self.h.get_private(p).to_numpy()
        model=factory(conf,cats);model.fit(xt,lab.to_numpy(int));classes=np.argsort(model.classes_)
        check(np.array_equal(np.asarray(model.classes_)[classes],[0,1,2]) and len(model.executor_.ensemble_configs)==n,'frozen class/member mismatch')
        for v in model.executor_.ensemble_configs:
            ix=v.subsample_ix
            check((ix is None and len(tr)<=3000) or (ix is not None and len(np.unique(ix))==len(ix)==min(len(tr),3000)),'unsupported budget')
        raw=unique_predict(model,'class',xq,True)[:,classes];check(np.isfinite(raw).all() and np.allclose(raw.sum(1),1,atol=1e-5),'invalid probabilities')
        self.h.put_private(p,pd.DataFrame(raw,columns=['0','1','2']));bind(receipt,dict(sha=sha(p)))
        del model;gc.collect();torch.cuda.empty_cache();return raw
    def original(self,q,t,a):
        root=SITE/'lqr_fi_source_balance_loco_v1';key='BDR_'+('native_'+t if a=='pooled' else 'single_'+a)
        p=root/'private'/(key+'.dpapi');check(sha(p)==read(root/'prediction_seal.json')['flows'][key],'source-balance seal changed')
        f=self.h.get_private(p);f=f[f.target.eq(t)].set_index(['person','family'],verify_integrity=True)
        r=f.loc[pd.MultiIndex.from_frame(q[['person','family']])]
        return member_frame(q,r.raw_p2.to_numpy())
    def collect(self,result,phase,c,t,scope,external=False,info='BDR',cal=False):
        dest=self.extrows if external else self.devrows
        for l,v in result.items():
            for metric,x in v.items():
                dest.append(dict(phase=phase,input=info,candidate=c,target=t,scope=scope,layer='person_mean_raw' if l=='calibrated_person' and not cal else l,quantity=metric,**packed(x)))
    def trial(self,c,phase='screen',negative=False):
        t0=time.perf_counter();full=phase=='confirmation';tag=c+('_permuted' if negative else '');z=self.dev[self.dev.role.eq('train')].reset_index(drop=True)
        if negative:z=permute(z,new_cols(z,c))
        scores={};errors=[]
        for t in SOURCES:
            q=z[z.db.eq(t)].reset_index(drop=True);q=q if full else select_people(q,1500,130021)
            sources=[a for a in SOURCES if a!=t];frames={}
            try:
                for a in ('pooled',*sources):
                    tr=z[z.db.isin(sources if a=='pooled' else [a])].reset_index(drop=True)
                    frames[a]=self.original(q,t,a) if full and c=='H0' and not negative else member_frame(q,self.fit(tr,q,'BDR',c,32 if full else 8,phase,t,a)[:,2])
                r=metrics(q,frames,self.y,t,full,True);scores[t]=r[EQ];self.collect(r,phase,tag,t,'original people and questionnaires')
                if c=='H0' or c.startswith('T') or '+' in c:
                    sub=q[q.had_history].reset_index(drop=True);per=pd.MultiIndex.from_frame(sub[['person','family']])
                    try:
                        if not len(sub) or held_forms(sub)!=held_forms(q):raise ArithmeticError('not all original forms in history stratum')
                        f={k:v.set_index(['person','family']).loc[per].reset_index() for k,v in frames.items()}
                        sr=metrics(sub,f,self.y,t,False,True);self.collect(sr,phase,tag,t,'same historical-available people; original forms')
                        key=(phase,t)
                        if c=='H0':self.base_sub[key]=sr[EQ]
                        elif key in self.base_sub:
                            for k in ('pooled','mean_single','delta'):self.dec.append(dict(phase=phase,candidate=tag,target=t,layer=EQ,scope='matched history subset; difference from H0',quantity='change_'+k,estimate=float(sr[EQ][k][0]-self.base_sub[key][k][0])))
                    except ArithmeticError as e:self.reg.append(dict(phase=phase,candidate=tag,target=t,scope='history subset only',status='insufficient support',reason=str(e)))
            except (ArithmeticError,MemoryError,RuntimeError) as e:errors.append(t+':'+type(e).__name__);self.reg.append(dict(phase=phase,candidate=tag,target=t,status='not estimable',reason=type(e).__name__))
        if ensure_all_points(scores):
            for k,v in macro(scores).items():self.devrows.append(dict(phase=phase,input='BDR',candidate=tag,target='equal four-source mean',scope='original people and questionnaires',layer=EQ,quantity=k,estimate=v))
        self.scores[phase,tag]=scores
        self.reg.append(dict(phase=phase,candidate=tag,status='completed all four' if len(scores)==4 else 'incomplete',reason=';'.join(errors),seconds=round(time.perf_counter()-t0,2),ensemble=32 if full else 8,seed=13,context_rows=3000))
    def common_panel(self):
        # Separate analytical unit, one record per actually available common questionnaire.
        z=self.blocks[self.blocks.role.eq('train')].reset_index(drop=True)
        for t in SOURCES:
            roster=select_people(self.dev[(self.dev.role=='train')&(self.dev.db==t)],1500,130021);others=[s for s in SOURCES if s!=t]
            q=z[z.db.eq(t)&z.person.isin(roster.person)].reset_index(drop=True)
            if not len(q):continue
            def run(q,sources,scope,trbase):
                tick=time.perf_counter();pred={}
                try:
                    for a in ('pooled',*sources):
                        tr=trbase[trbase.db.isin(sources if a=='pooled' else [a])].reset_index(drop=True)
                        pred[a]=member_frame(q,self.fit(tr,q,'BDR','F_COMMON',8,'common_form',t,a)[:,2])
                    rr=metrics(q,pred,self.y,t,False,True);self.collect(rr,'common_form','F_COMMON',t,scope)
                except (ArithmeticError,MemoryError,RuntimeError) as e:
                    self.reg.append(dict(phase='common_form',candidate='F_COMMON',target=t,scope=scope,status='not estimable',reason=str(e) if isinstance(e,ArithmeticError) else type(e).__name__));return
                self.reg.append(dict(phase='common_form',candidate='F_COMMON',target=t,scope=scope,status='completed',seconds=round(time.perf_counter()-tick,2)))
            run(q,others,'new common-form union; same people/forms across arms; not historical +.022',z)
            for b in held_forms(q):
                eligible_sources=[s for s in others if ((z.db==s)&(z.family==b)).any()]
                if len(eligible_sources)>=2:run(q[q.family.eq(b)].reset_index(drop=True),eligible_sources,'partial-source '+b+': '+','.join(eligible_sources),z[z.family.eq(b)])
                else:self.reg.append(dict(phase='partial-source',candidate=b,target=t,status='only one or zero other developers with same block; pooled vs average undefined'))
    def decide(self):
        self.trial('H0')
        candidates=['H1','H2','T1','T2']
        if sum(self.dev[(self.dev.role=='train')&(self.dev.db==s)].groupby('person').had_two.first().sum()>=100 for s in SOURCES)>=2:candidates.append('T3')
        else:self.reg.append(dict(phase='screen',candidate='T3',status='two historical dates insufficient in multiple development cohorts'))
        candidates.append('P1') # no single common block across all five; capped at two original forms
        for c in candidates:self.trial(c)
        self.reg.append(dict(phase='measurement',candidate='H3',status='not applied',reason='no evidence for two invariant items linking one construct and response scale across the CES-D / SWLS / CASP / support network; no HCAP parameters borrowed'))
        def rank(cs,phase,confirm=False):
            base=self.scores[phase,'H0'];valid=[c for c in cs if qualifies(base,self.scores.get((phase,c),{}),confirm)]
            return sorted(valid,key=lambda c:(-macro(self.scores[phase,c])['delta'],-macro(self.scores[phase,c])['pooled'],c))
        found=rank(candidates,'screen');hc=[c for c in found if c.startswith('H')];tc=[c for c in found if c.startswith('T')]
        if hc and tc:
            combo=hc[0]+'+'+tc[0];self.trial(combo);candidates.append(combo)
        else:self.reg.append(dict(phase='screen',candidate='H+T',status='not triggered; both separate routes must improve'))
        choices=rank(candidates,'screen')[:2]
        # Structural absence exists in these questionnaire families: an outcome-free mask-preserving check even if all alternatives disappoint.
        neg=choices[0] if choices else 'H2';self.trial(neg,'screen',True)
        self.common_panel()
        self.trial('H0','confirmation')
        for c in choices:self.trial(c,'confirmation')
        accepted=rank(choices,'confirmation',True)
        if accepted:
            # Missing-pattern safeguard with the same full roster, members and seed.
            c=accepted[0];self.trial(c,'confirmation',True)
            q=self.scores['confirmation',c+'_permuted']
            if not ensure_all_points(q) or macro(self.scores['confirmation',c])['pooled']<=macro(q)['pooled']:
                self.reg.append(dict(phase='confirmation',candidate=c,status='content advantage over mask-preserving control unconfirmed'))
                accepted=accepted[1:]
                if accepted:
                    c=accepted[0];self.trial(c,'confirmation',True);q=self.scores['confirmation',c+'_permuted']
                    if not ensure_all_points(q) or macro(self.scores['confirmation',c])['pooled']<=macro(q)['pooled']:accepted=[]
        for (ph,c),v in self.scores.items():
            base=self.scores[ph,'H0']
            for t in v.keys()&base.keys():
                a,b=base[t],v[t];dp=b['pooled']-a['pooled'];ds=b['mean_single']-a['mean_single'];dd=b['delta']-a['delta']
                check(np.allclose(dd,dp-ds,atol=1e-12,equal_nan=True),'development decomposition')
                for k,arr in [('change_pooled',dp),('change_mean_single',ds),('change_delta',dd),('new_pooled_minus_old_best',b['pooled']-a['best_single']),('new_pooled_minus_new_best',b['pooled_minus_best'])]:
                    self.dec.append(dict(phase=ph,candidate=c,target=t,layer=EQ,scope='original roster',quantity=k,**packed(arr)))
        decision=dict(lock=self.lock,screened=candidates,confirmed=choices,winner=accepted[0] if accepted else None,all_four_baseline_complete=ensure_all_points(self.scores['confirmation','H0']),screen_failures=[c for c in candidates if not ensure_all_points(self.scores['screen',c])],
                      full_confirmation={c:macro(self.scores['confirmation',c]) for c in ['H0',*choices] if ensure_all_points(self.scores['confirmation',c])})
        bind(self.job/'selection_before_external.json',decision);return decision

    def external(self,decision,cnblocks):
        """No test label is accessed before *every* planned prediction is collected and sealed."""
        from private_cache import get
        from fit_gain import calibrated
        c=decision['winner'];check(c is not None and decision==read(self.job/'selection_before_external.json'),'unlocked external')
        h=self.h;ext=self.cn;hist=SITE/'lqr_fi_gao_method_completion_v1';oldseal=read(hist/'A_external_seal.json')['flows']
        cy=h.labels(self.dev.loc[self.dev.role.eq('calibrate'),'person'].unique(),SOURCES)
        areas={'original':(self.dev,ext,list(SOURCES),c)}
        if c.startswith('H') or '+' in c:
            if len(cnblocks):
                areas['new common questionnaires']=(self.blocks,cnblocks,list(SOURCES),'F_COMMON')
                for form in held_forms(cnblocks):
                    sources=[s for s in SOURCES if ((self.blocks.family==form)&(self.blocks.db==s)).any()]
                    if len(sources)>=2:areas['partial:'+form]=(self.blocks[self.blocks.family==form],cnblocks[cnblocks.family==form],sources,'F_COMMON')
        paths={};meta={}
        for area,(d,q,sources,method) in areas.items():
            for info,n in [('BDR',32),('BR',64)]:
                for a in ('pooled',*sources):
                    aa=d[d.db.isin(sources if a=='pooled' else [a])];tr=aa[aa.role=='train'];cal=aa[aa.role=='calibrate']
                    if area=='original':
                        oldkey=info+'_'+a;p=hist/'private'/('A_'+oldkey+'.dpapi')
                        check(sha(p)==oldseal[oldkey],'changed frozen external prediction')
                        paths[area,info,'old',a]=p
                    cp=self.fit(tr,cal,info,method,n,'calibrate', 'CHARLS',a)
                    xp=self.fit(tr,q,info,method,n,'sealed prediction','CHARLS',a)
                    f=calibrated(h,cal,cp,q,xp,cy,False)
                    name=hashlib.sha256(json.dumps([area,info,method,a,self.lock]).encode()).hexdigest()
                    p=self.pr/('external_'+name+'.dpapi');rc=p.with_suffix('.json')
                    if rc.exists():
                        check(sha(p)==read(rc)['sha'] and h.get_private(p).equals(f.reset_index(drop=True)),'external cache mismatch')
                    else:
                        h.put_private(p,f.reset_index(drop=True));bind(rc,dict(sha=sha(p)))
                    paths[area,info,'new',a]=p
        proof={'|'.join(k):sha(p) for k,p in paths.items()}
        bind(self.job/'external_predictions_sealed.json',dict(selection=sha(self.job/'selection_before_external.json'),flows=proof))
        self.mark('ALL_EXTERNAL_PREDICTIONS_SEALED',flows=len(paths))
        y=get('people_CHARLS',columns=['person','stage']).set_index('person',verify_integrity=True).stage.loc[ext.person.unique()]
        for area,(_,q,sources,method) in areas.items():
            for info in ('BDR','BR'):
                for scope,qq in [('all original evaluation people' if area=='original' else area,q)]+([('same historical-available people only',q[q.had_history])] if area=='original' else []):
                    qq=qq.reset_index(drop=True);keys=pd.MultiIndex.from_frame(qq[['person','family']]);mapped={}
                    for version in (('old','new') if area=='original' else ('new',)):
                        frames={}
                        for a in ('pooled',*sources):
                            k=(area,info,version,a);p=paths[k];check(sha(p)==proof['|'.join(k)],'post-seal change')
                            frames[a]=h.get_private(p).set_index(['person','family'],verify_integrity=True).loc[keys].reset_index()
                        try:
                            if not len(qq) or held_forms(qq)!=held_forms(q):raise ArithmeticError('one or more frozen forms absent')
                            rr=metrics(qq,frames,y,'CHARLS',True,True)
                        except ArithmeticError as e:
                            if scope=='all original evaluation people':raise
                            self.reg.append(dict(phase='external',candidate=method,target='CHARLS',scope=scope,status='insufficient sample support',reason=str(e)));continue
                        mapped[version]=rr
                        self.collect(rr,'external',version+' / '+('H0' if version=='old' else method),'CHARLS',scope,True,info,True)
                    if set(mapped)=={'old','new'}:
                        for l,old in mapped['old'].items():
                            new=mapped['new'][l];single=lambda v:{a:v[a] for a in ('pooled',*sources)}
                            if scope=='all original evaluation people' and l==EQ:
                                expected={'BR':(.744,.721,.023),'BDR':(.805,.783,.022)}[info]
                                check(all(abs(float(old[k][0])-v)<=.000501 for k,v in zip(('pooled','mean_single','delta'),expected)),'original China results failed to reproduce')
                                if info=='BDR':self.goals={'+0.08':bool(new['delta'][0]>=.08),'+0.10':bool(new['delta'][0]>=.10)}
                            for k,v in decompose(single(old),single(new),single(new),sources).items():
                                if 'selected' in k:continue
                                self.dec.append(dict(phase='external',input=info,candidate=c,target='CHARLS',layer=l,scope=scope,quantity=k,**packed(v)))
                            self.dec.append(dict(phase='external',input=info,candidate=c,target='CHARLS',layer=l,scope=scope,quantity='new_pooled_minus_new_best',**packed(new['pooled_minus_best'])))
