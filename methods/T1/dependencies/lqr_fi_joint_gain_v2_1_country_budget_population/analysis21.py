"""Frozen four-source, country, and budget experiments. Researcher-local only."""
import gc,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from rules21 import SOURCES,FORMS,INFOS,SEEDS,check,band,ranked,take,v21_plans
from run_evidence import read,bind,sha,SITE

class ReplayUnavailable(ValueError):pass

def official_country(d):
    from cohort_data import load_table,idstr,vl,num
    from private_cache import get
    ids=pd.Index(d.loc[d.db.eq('SHARE'),'person'].unique(),name='person')
    def official(fid):
        a=load_table(fid,['mergeid','country']);i='SHARE:'+idstr(a.mergeid)
        b=pd.Series(num(a.country).to_numpy(),index=i);b=b[b.index.isin(ids)]
        by=b.groupby(level=0);disagree=by.nunique().gt(1).reindex(ids,fill_value=False)
        return by.first().reindex(ids),disagree
    orig,dup1=official('F13222');native,dup2=official('F13393')
    cached=get('people_SHARE',columns=['person','country']).set_index('person',verify_integrity=True).country
    old=num(cached.reindex(ids));arch_mismatch=~(old.eq(orig)|(old.isna()&orig.isna()))
    labels={int(float(k)):str(v).strip() for k,v in vl('F13222','country').items() if 10<=pd.to_numeric(k,errors='coerce')<=99}
    both=orig.notna()&native.notna()
    conflict=(both&orig.ne(native))|dup1|dup2|arch_mismatch;valid=orig.isin(labels)&~conflict
    codes={k:f'SHARE-{k}: {v}' for k,v in labels.items()}
    # Official W6 standard survey includes 18 countries; dictionary-only codes without W6 rows are not silently treated as participants.
    w6=(11,12,13,15,16,17,18,19,20,23,25,28,29,31,33,34,35,47)
    mapped=orig.where(valid).map(codes);unknown='SHARE: country not verified'
    s=d.person.map(mapped).fillna(unknown).where(d.db.eq('SHARE'),d.db)
    universe=sorted({codes[k] for k in w6 if k in codes}|set(mapped.dropna())|({unknown} if (~valid).any() else set()))
    notes={c:dict(native_confirmed=band(int((both&~conflict&mapped.eq(c)).sum())),
                 harmonized_only=band(int((native.isna()&mapped.eq(c)).sum())),
                 conflict=band(int(conflict.sum())) if c==unknown else '0') for c in universe}
    return s,universe,notes

def coverage(d,y,h,universe,notes):
    out=[];eligible=[]
    for c in universe:
        sub=d[d.nation.eq(c)];train=sub[sub.role.eq('train')]
        observed=y.reindex(train.person.unique()).dropna()
        ok=c!='SHARE: country not verified' and len(train)>0 and set(observed)=={0,1,2}
        if ok:eligible.append(c)
        reason='eligible' if ok else ('country unverified' if 'not verified' in c else 'no training records' if not len(train) else 'missing frozen training class')
        for role,g in [('all eligible modelling roles',sub),('train',train),('calibrate',sub[sub.role.eq('calibrate')])]:
            p=g.drop_duplicates('person');v=y.reindex(p.person)
            r=dict(country=c,role=role,eligibility=reason,people_band=band(len(p)),forms_band=band(len(g)),
                   labelled_people_band=band(v.notna().sum()),frail_band=band(v.eq(2).sum()),nonfrail_band=band(v.isin([0,1]).sum()),
                   **{'class'+str(k)+'_band':band(v.eq(k).sum()) for k in (0,1,2)},**notes.get(c,{}))
            out.append(dict(r,item='all',available_band=band(len(g))))
            for col in h.R:out.append(dict(r,item='scorable rows: '+col,available_band=band(g[col].notna().sum())))
            for col in ('language','family'):
                for n,z in g.groupby(col,dropna=False):
                    # Do not attach a potentially identifying rare language to a named country.
                    if col=='language' and z.person.nunique()<10:continue
                    out.append(dict(r,item=col+': '+str(n),available_band=band(z.person.nunique())))
    return eligible,out

class Study:
    def __init__(self,h,job,lock,configs,weight,mark,dev,china):
        self.h,self.job,self.lock,self.cfg,self.weight,self.mark=h,job,lock,configs,weight,mark
        self.pr=job/'private';self.all=dev;self.cn=china
        self.mm=dev[h.valid_scope(dev)].reset_index(drop=True);self.cnmm=china[h.valid_scope(china)].reset_index(drop=True)
        self.sets={'MM':self.cnmm,'all':self.cn};self.specs=[];self.reg=[];self.desc=[];self.mapping_issues=[]
        self.hist=SITE/'lqr_fi_gao_method_completion_v1';self.orig=read(self.hist/'A_external_seal.json')['flows']
        self.allocation={};self.cover=[];self.elig=[];self.v2=None
    def setup(self):
        self.mark('FREEZING_SHARE_COUNTRIES_BEFORE_CHINA_PREDICTIONS')
        d=self.mm
        try:nat,universe,notes=official_country(d)
        except (ValueError,KeyError,FileNotFoundError) as e:
            # A product/key mismatch affects the country branch, not full-source comparisons C and B.
            nat=d.db.replace({'SHARE':'SHARE: country not verified'});universe=['SHARE: country not verified'];notes={}
            self.mapping_issues.append(type(e).__name__+': official SHARE country link not verified')
        self.mm=d.assign(nation=nat)
        share=self.mm[self.mm.db.eq('SHARE')]
        sy=self.h.labels(share.person.unique(),['SHARE'])
        self.elig,self.cover=coverage(share,sy,self.h,universe,notes)
        self.capacity={k:g.person.nunique() for k,g in self.mm[self.mm.role.eq('train')].groupby('nation')}
        bind(self.job/'country_lock.json',dict(lock=self.lock,eligible=self.elig,coverage=self.cover,
             prelabel_budget_capacity={s:int(n) for s,n in self.capacity.items()},linkage_exceptions=self.mapping_issues))
    def counts(self,tr,ca):
        return dict(train_people=int(tr.person.nunique()),train_rows=len(tr),cal_people=int(ca.person.nunique()))
    def saved(self,path,digest,counts,source):
        check(path.is_file() and sha(path)==digest,'sealed prediction hash mismatch')
        return dict(path=str(path),digest=digest,status='ok',origin=source,**counts)
    def old(self,info,arm,d,rep):
        tr,ca=self.roles(d);n=self.counts(tr,ca)
        if rep=='H0':
            k=info+'_'+arm;return self.saved(self.hist/'private'/('A_'+k+'.dpapi'),self.orig[k],n,'sealed Gao replay')
        old,dec=self.v2;tag=hashlib.sha256(json.dumps(['original',info,rep,arm,dec['lock']]).encode()).hexdigest()
        f=read(old/'external_predictions_sealed.json')
        check(f['selection']==sha(old/'selection_before_external.json'),'V2 selection not sealed')
        return self.saved(old/'private'/('external_'+tag+'.dpapi'),f['flows']['original|'+info+'|new|'+arm],n,'sealed V2 prediction')
    @staticmethod
    def roles(d):return tuple(d[d.role.eq(r)].reset_index(drop=True) for r in ('train','calibrate'))
    def fit(self,info,tr,ca,target,arm,rep='H0',general_ref=False):
        """Keys include all fitted inputs, labels, roster/order, role and target. Private memo enables precise restart."""
        from core41 import factory,support
        from local_models import torch
        h=self.h;q=self.sets[target] if rep=='H0' else self.rich_ch
        tr=tr.reset_index(drop=True);ca=ca.reset_index(drop=True)
        n=self.counts(tr,ca);ids=tr.person.unique()
        if not len(ids):return dict(status='no_training_people',**n)
        yy=h.labels(ids,SOURCES);lab=tr.person.map(yy)
        if set(lab)!={0,1,2}:return dict(status='fixed_three_class_target_unsupported',**n)
        check(tr.role.eq('train').all() and (ca.empty or ca.role.eq('calibrate').all()),'invalid training/calibration roles')
        for u,v in ((tr,ca),(tr,q),(ca,q)):
            check(set(u.person).isdisjoint(v.person) and set(u.household).isdisjoint(v.household),'cross-role membership')
        if rep=='H0':(xt,xc,xq),cats,prep=h.matrices(tr,[ca,q],info,True)
        else:
            from analysis_v2 import mat
            (xt,xc,xq),cats,prep=mat(h,tr,[ca,q],info,rep)
        cy=h.labels(ca.person.unique(),SOURCES) if len(ca) else None
        digest=hashlib.sha256(json.dumps([self.lock,info,rep,self.cfg[info],cats,prep,general_ref],sort_keys=True).encode())
        for z in (tr,ca,q):digest.update(h.frame_hash(z[['person','household','family']]).encode())
        for arr in (xt,xc,xq,lab.to_numpy(dtype='int8'),np.array([]) if cy is None else ca.person.map(cy).to_numpy(dtype='int8')):
            arr=np.ascontiguousarray(arr);digest.update(str((arr.shape,arr.dtype)).encode());digest.update(arr.tobytes())
        token=digest.hexdigest();f=self.pr/('pred_'+token+'.dpapi');rc=f.with_suffix('.json')
        if rc.exists():
            v=read(rc);check(v.get('token')==token,'cache signature mismatch')
            return self.saved(f,v['sha'],n,'reused verified fit') if v['status']=='ok' else dict(n,status=v['status'])
        self.mark('FITTING_PREDECLARED_MODEL',scenario=self.phase,input=info,training_unit=arm)
        m=None
        try:
            m=factory(self.cfg[info],cats);m.fit(xt,lab.to_numpy(dtype=int))
            check(list(m.classes_)==[0,1,2],'fixed three-class mapping changed')
            audit=support(m,tr,self.cfg[info],self.weight)
            prob=(np.concatenate([h.predict(m,xc,True),h.predict(m,xq,True)]) if rep!='H0' and len(ca)
                  else h.predict(m,np.concatenate([xc,xq]),True))
        except (RuntimeError,ArithmeticError,ValueError,MemoryError) as e:
            if isinstance(e,ValueError) and str(e)=='fixed three-class mapping changed':raise
            reason='fit_or_prediction_failure_'+type(e).__name__
            # Detailed error stays on the licensed computer; never publish values or keys in exception messages.
            import traceback
            (self.pr/('error_'+token+'.txt')).write_text(traceback.format_exc(),encoding='utf8')
            bind(rc,dict(token=token,status=reason));return dict(n,status=reason)
        finally:
            del m;gc.collect();torch.cuda.empty_cache()
        check(prob.shape==(len(ca)+len(q),3) and np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all() and np.allclose(prob.sum(1),1,atol=1e-5),'invalid prediction probability')
        p=prob[len(ca):];means=h.means(q,p);pc=pd.Series(np.nan,index=means.index);cal_status='no_budget_or_classes'
        if cy is not None and set(cy)=={0,1,2}:
            try:
                off=h.calibrator(h.means(ca,prob[:len(ca)]),cy)
                pc=pd.Series(h.cal_apply(means.to_numpy(),off)[:,2],index=means.index)
                check(np.isfinite(pc).all(),'invalid calibration');cal_status='development_calibrated'
            except (ValueError,RuntimeError,ArithmeticError):
                pc=pd.Series(np.nan,index=means.index);cal_status='calibration_unavailable'
        if general_ref:
            g=SITE/'lqr_fi_general_bd_bdr';old=g/'private/BDR.dpapi';meta=read(old.with_suffix('.json'))
            if not (meta['pred']==read(g/'both_sealed.json')['BDR']==sha(old) and meta['lock']==sha(g/'lock.json') and
                    meta['inputs']==h.signature(self.all,self.cn,tr,ca,'BDR',{}) and meta['fit']==audit['fitted_core_sha256']):
                raise ReplayUnavailable('general BDR replay fingerprint mismatch')
            actual=h.get_private(old).set_index('person',verify_integrity=True).sort_index();mu=means.sort_index()
            if not (mu.index.equals(actual.index) and np.max(np.abs(mu.to_numpy()-actual[['raw_'+v for v in h.P]].to_numpy()))<=1e-4 and
                    pc.notna().all() and np.max(np.abs(pc.loc[actual.index].to_numpy()-actual.p2.to_numpy()))<=1e-4):
                raise ReplayUnavailable('general BDR replay outside tolerance')
            pc=actual.p2
        out=q[['person','household','family']].copy();out['raw_p2']=p[:,2];out['person_p2']=out.person.map(pc)
        h.put_private(f,out);bind(rc,dict(token=token,status='ok',sha=sha(f),calibration=cal_status,fit=audit['fitted_core_sha256']))
        return self.saved(f,sha(f),n,'new frozen fit')
    def spec(self,scenario,info,arms,target='MM',seed=0,budget=0,frame='full',rep='H0'):
        x=dict(scenario=scenario,input=info,target=target,seed=int(seed),budget=int(budget),comparison_set=frame,representation=rep)
        check('pooled' in arms and len(arms)>1,'invalid comparison')
        self.specs.append(dict(**x,arms=arms))
        for a,v in arms.items():
            self.reg.append(dict(**x,arm=a,status=v['status'],origin=v.get('origin','not fitted'),train_people_band=band(v['train_people']),
               train_form_rows_band=band(v['train_rows']),development_calibration_people_band=band(v['cal_people']),actual_labels_if_exact_design=v.get('budget_labels',''),available_if_short_band=v.get('available_if_short_band','')))
    def country(self,rep='H0'):
        d=self.mm if rep=='H0' else self.rich;others=[s for s in SOURCES if s!='SHARE'];countries=self.elig
        self.phase='country' if rep=='H0' else 'V2_winner'
        for info in (INFOS if rep=='H0' else ['BDR']):
            old={a:self.old(info,a,d if a=='pooled' else d[d.db.eq(a)],rep) for a in ('pooled',*SOURCES)}
            self.spec('A0_databases',info,old,rep=rep)
            if not countries:continue
            units={a:self.fit(info,*self.roles(d[d.nation.eq(a)]),'MM',a,rep) for a in countries}
            subset=d[d.db.ne('SHARE')|d.nation.isin(countries)]
            eligible_share=subset[subset.db.eq('SHARE')]
            all_matched=len(subset)==len(d)
            arm=old['pooled'] if all_matched else self.fit(info,*self.roles(subset),'MM','pooled eligible countries',rep)
            singles={**{a:old[a] for a in others},**units}
            self.spec('A_country_matched',info,dict(pooled=arm,**singles),rep=rep)
            if rep!='H0':continue
            if not all_matched:self.spec('A_country_full_pool',info,dict(pooled=old['pooled'],**singles),rep=rep)
            if len(units)>=2:
                sp=old['SHARE'] if all_matched else self.fit(info,*self.roles(eligible_share),'MM','SHARE eligible countries')
                self.spec('A_SHARE_matched',info,dict(pooled=sp,**units))
                if not all_matched:self.spec('A_SHARE_full_pool',info,dict(pooled=old['SHARE'],**units))
    def population(self):
        self.phase='general_population'
        for info in INFOS:
            arms={}
            for a in ('pooled',*SOURCES):
                tr,ca=self.roles(self.all if a=='pooled' else self.all[self.all.db.eq(a)])
                if not getattr(self,'general_verified',True):
                    arms[a]=dict(train_people=0,train_rows=0,cal_people=0,status='general_population_roster_unverified');continue
                try:arms[a]=self.fit(info,tr,ca,'all',a,general_ref=(a=='pooled' and info=='BDR'))
                except ReplayUnavailable:arms[a]=dict(self.counts(tr,ca),status='archived_general_BDR_replay_not_verified')
            self.spec('C_general_to_general',info,arms,'all');self.spec('C_general_to_MM',info,arms)
            old=next(v['arms'] for v in self.specs if v['scenario']=='A0_databases' and v['input']==info)
            self.spec('C_MM_to_MM',info,old)
    def budgets(self,rep='H0'):
        d=self.mm if rep=='H0' else self.rich
        tr=d[d.role.eq('train')]
        self.phase='budget' if rep=='H0' else 'V2_winner_B1'
        for seed in SEEDS:
            ranks=ranked(tr,'db',seed)
            pack=list(v21_plans(SOURCES,{s:len(v) for s,v in ranks.items()}))
            cr=ranked(tr[tr.nation.ne('SHARE: country not verified')],'nation',seed)
            # No outside-budget FI labels used to determine who may supply 500 labels.
            countries=[s for s in cr if len(cr[s])>=500]
            if rep=='H0' and any(s.startswith('SHARE-') for s in countries) and len(countries)>=2:pack.append(('B3_countries',500,countries,'capacity_only'))
            for mode,n,units,frm in pack:
                if rep!='H0' and (mode,n,frm)!=('B1_equal_total',500,'all_four'):continue
                rs=cr if mode=='B3_countries' else ranks
                for info in (INFOS if rep=='H0' else ['BDR']):
                    arms={}
                    for a in ('pooled',*units):
                        ids,ok,_=take(rs,units if a=='pooled' else [a],n,mode=='B2_shared')
                        x=tr[tr.person.isin(ids)]
                        v=self.fit(info,x,x.iloc[:0],'MM',a,rep) if ok else dict(train_people=0,train_rows=0,cal_people=0,available_if_short_band=band(len(ids)),status='insufficient_distinct_people_for_budget')
                        arms[a]=dict(v,budget_labels=len(ids) if ok else '')
                    self.spec(mode,info,arms,seed=seed,budget=n,frame=frm,rep=rep)
    def winner(self,old,decision):
        w=decision['winner'];self.v2=(old,decision)
        if not w:return
        rr={}
        for s in (*SOURCES,'CHARLS'):
            f=old/'private'/(s+'_original_forms.dpapi');memo=read(old/'private'/(s+'_features.json'))
            check(memo['inputs']['lock']==decision['lock'] and memo['hashes'][0]==sha(f),'V2 feature provenance differed')
            z=self.h.get_private(f);orig=self.mm[self.mm.db.eq(s)] if s!='CHARLS' else self.cnmm
            check(z[['person','family','household']].reset_index(drop=True).equals(orig[['person','family','household']].reset_index(drop=True)),'V2 features on different rows')
            rr[s]=z.assign(nation=orig.nation.to_numpy()) if s!='CHARLS' else z
        self.rich=pd.concat([rr[s] for s in SOURCES],ignore_index=True);self.rich_ch=rr['CHARLS']
        self.country(w);self.budgets(w)
