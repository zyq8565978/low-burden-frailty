"""Researcher-only sealed prediction store, matched country comparison and paired evaluation."""
import hashlib,json,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from design22 import SOURCES,SEEDS,need
from run_evidence import read,bind,write,sha,SITE
from rules21 import band
from gain_eval import EQ,measures
from metrics import summary
from dev22 import transfer

def prior_plans(top,up):
    """Only resolve files actually attested by the released V2.1 prediction seal."""
    job=SITE/'lqr_fi_joint_gain_v2_1_country_budget_population';v2=SITE/'lqr_fi_joint_gain_v2_representation'
    fp=job/'all_predictions_sealed.json';need(sha(fp)==up['V21_seal'],'unbound V2.1 seal')
    seal=read(fp);need(sha(job/'country_lock.json')==seal['country'] and seal['lock']==sha(job/'lock.json'),'country or prediction lock mismatch')
    wanted=[r for r in seal['plans'] if r['target']=='MM' and (r['scenario'] in ('A0_databases','A_country_matched') or (r['scenario'],r['comparison_set'],r['budget'],r['input'])==('B1_equal_total','all_four',500,'BDR'))]
    path={}
    for root,pattern in [(job/'private','pred_*.json'),(v2/'private','external_*.json')]:
        for p in root.glob(pattern):
            m=read(p)
            if m.get('sha'):path[m['sha']]=p.with_suffix('.dpapi')
    g=SITE/'lqr_fi_gao_method_completion_v1'
    with __import__('zipfile').ZipFile(top/g.name/'REVIEWED_GAO_COMPLETION_AGGREGATES.zip') as z:
        need(json.loads(z.read('A_execution_status.json'))['external_seal']==sha(g/'A_external_seal.json'),'historical comparison seal')
    for k,v in read(g/'A_external_seal.json')['flows'].items():path[v]=g/'private'/('A_'+k+'.dpapi')
    def checked(k):
        p=path[k];need(p.is_file() and sha(p)==k,'archived external prediction integrity');return str(p)
    specs={}
    for r in wanted:
        key=(r['scenario'],r['input'],r['representation'],r['seed'])
        specs[key]={a:(dict(path=checked(m['digest']),digest=m['digest'],people=band(m['train_people']),status='ok') if m['status']=='ok' else dict(status=m['status'])) for a,m in r['arms'].items()}
    # V2.1 did not package the BR/T1 four-source comparison; recover the actual released V2 flows.
    f=read(v2/'external_predictions_sealed.json')
    need(f['selection']==sha(v2/'selection_before_external.json'),'V2 external selection mismatch')
    car={}
    for a in ('pooled',*SOURCES):
        k=f['flows']['original|BR|new|'+a];m=specs['A0_databases','BR','H0',0][a]
        car[a]=dict(path=checked(k),digest=k,status='ok',people=m.get('people',''))
    specs['A0_databases','BR','T1',0]=car
    return specs,read(job/'country_lock.json')['eligible']

class Bank:
    def __init__(self,fit,dev,cn,final,choice,top,up):
        self.fit,self.dev,self.cn,self.final,self.choice,self.top=fit,dev,cn,final,choice,top
        self.y=fit.h.labels(dev.person.unique(),SOURCES)
        self.prior,self.original=prior_plans(top,up);self.spec={};self.alg={};self.clin={};self.events=[];self.cover=[];self.repairs=[]
        self.fit.conf.update(B=dict(fit.conf['BR']),BD=dict(fit.conf['BDR']))
    def flow(self,d,q,info,c,alg='TabPFN',partial=False,ctx=''):
        from clinical22 import freeze_tolerances
        h=self.fit.h;tr=d[d.role.eq('train')].reset_index(drop=True);ca=d[d.role.eq('calibrate')].reset_index(drop=True)
        q=q.reset_index(drop=True);base=dict(people=band(tr.person.nunique()))
        need(set(ca.person).isdisjoint(q.person) and set(ca.household).isdisjoint(q.household),'calibration overlaps target')
        ky=[self.fit.lock,sha(self.fit.job/'selection_before_external.json'),sha(self.fit.job/'terminal_software.json'),info,c,alg,partial]
        for v in (tr,ca,q):ky.append(h.frame_hash(v))
        token=hashlib.sha256(json.dumps(ky).encode()).hexdigest()
        rc=self.fit.pr/('evaluation_'+token+'.json');p=rc.with_suffix('.dpapi')
        if rc.is_file():
            m=read(rc)
            if m['status']=='ok':need(sha(p)==m['digest'],'evaluation file changed')
            return m
        self.fit.mark('SEALED_PREDICTION_IN_PROGRESS',scope=ctx,algorithm=alg,input=info)
        try:
            raw,cl=self.fit.run(tr,q,info,c,self.y,alg=alg,partial=partial,context=ctx)
            f=q[['person','family','household']].copy();f['raw_p2']=raw[:,cl.index(2)];f['person_p2']=np.nan;off=None;cuts=None
            if cl==[0,1,2] and len(ca) and set(self.y.loc[ca.person.unique()])=={0,1,2}:
                cp,cc=self.fit.run(tr,ca,info,c,self.y,alg=alg,partial=partial,context=ctx+' development calibration')
                need(cc==cl,'calibration class map');mu=h.means(ca,cp)
                try:
                    off=h.calibrator(mu,self.y).tolist();cals=h.cal_apply(mu.to_numpy(),off)[:,2]
                    pp=h.means(q,raw);pc=pd.Series(h.cal_apply(pp.to_numpy(),off)[:,2],index=pp.index)
                    f['person_p2']=f.person.map(pc);cuts=freeze_tolerances(self.y.loc[mu.index].eq(2).to_numpy(),cals)
                except (ArithmeticError,ValueError) as e:
                    off=None;self.events.append(dict(scope=ctx,algorithm=alg,input=info,status='raw probabilities only; calibration not estimable',reason=type(e).__name__))
            h.put_private(p,f)
            m=dict(**base,status='ok',path=str(p),digest=sha(p),offset=off,cuts=cuts,classes=cl)
        except (ArithmeticError,RuntimeError,MemoryError) as e:
            (self.fit.pr/('failure_'+token+'.txt')).write_text(traceback.format_exc(),encoding='utf8')
            m=dict(**base,status='not_estimable_'+type(e).__name__,classes=None)
        bind(rc,m);return m
    def predict_all(self):
        from analysis21 import official_country
        h=self.fit.h;c=self.cn;d=self.dev;final=self.final;strong=self.choice
        try:
            nat,univ,_=official_country(d);d=d.assign(nation=nat)
            expnames={'SHARE-29: Poland','SHARE-33: Portugal','SHARE-34: Slovenia'}
            old=[];extra=[]
            for a in univ:
                g=d[(d.nation==a)&(d.role=='train')];classes=sorted(set(self.y.loc[g.person.unique()]))
                if classes==[0,1,2] and 'not verified' not in a:old.append(a)
                if a in expnames and classes==[1,2]:extra.append(a)
                self.cover.append(dict(unit=a,training_people_band=band(g.person.nunique()),observed_classes=';'.join(map(str,classes)),status='original' if a in old else 'added: no class 0' if a in extra else 'not in expanded comparison'))
            need(set(old)==set(self.original) and len(old)==15,'original eligible country set no longer matches release')
            frames={'matched_18':['HRS','ELSA','MHAS',*sorted(old)]}
            if extra:frames['expanded']=['HRS','ELSA','MHAS',*sorted(old+extra)]
        except (FileNotFoundError,KeyError) as e:
            self.events.append(dict(scope='country mapping',status='unavailable',reason=type(e).__name__));frames={}
        self.sizes={k:len(v) for k,v in frames.items()}
        bind(self.fit.job/'country_set_pre_evaluation.json',dict(units=frames,coverage=self.cover))
        for info in ('BDR','BR'):
            prior=lambda rep,arm:self.prior.get(('A0_databases',info,rep,0),{}).get(arm)
            arms={};hi={}
            for a in ('pooled',*SOURCES):
                dd=d if a=='pooled' else d[d.db.eq(a)]
                if a=='pooled':
                    for alg in ('TabPFN','CatBoost','LightGBM','XGBoost'):
                        r=self.flow(dd,c,info,final,alg,ctx='four sources to CHARLS');self.alg[info,alg]=r
                    arms[a]=self.alg[info,'TabPFN']
                    if prior(final,a) and arms[a]['status']=='ok':self.repairs.append((arms[a],prior(final,a),info))
                    hi[a]=arms[a]
                else:
                    arms[a]=prior(final,a) or self.flow(dd,c,info,final,ctx=a)
                    hi[a]=arms[a] if strong[a]==final else (prior(strong[a],a) or self.flow(dd,c,info,strong[a],ctx='development-selected '+a))
            self.spec['four',info]=arms;self.spec['strong_four',info]=hi
            for label,units in frames.items():
                these={};oldcountry=self.prior.get(('A_country_matched',info,final,0),{})
                for a in units:
                    if a in arms:these[a]=arms[a];continue
                    previous=self.spec.get(('matched_18',info),{}).get(a)
                    these[a]=oldcountry.get(a) or previous or self.flow(d[d.nation.eq(a)],c,info,final,partial=a not in self.original,ctx=a)
                group=d[d.nation.isin(units)]
                these['pooled']=(oldcountry.get('pooled') if label=='matched_18' else None) or (arms['pooled'] if len(group)==len(d) else self.flow(group,c,info,final,ctx=label+' matched pooled'))
                self.spec[label,info]=these
            baseline=info.replace('R','')
            self.clin['CHARLS',info]=arms['pooled']
            self.clin['CHARLS',baseline]=self.flow(d,c,baseline,'H0',ctx='clinical comparator to CHARLS')
            for t in SOURCES:
                train=d[d.db.ne(t)];q=d[d.db.eq(t)&d.role.eq('calibrate')]
                for i,rep in ((info,final),(baseline,'H0')):
                    self.clin[t,i]=self.flow(train,q,i,rep,ctx='clinical leave-out '+t)
        def safe(x):return {k:v for k,v in x.items() if k in ('status','digest','classes','people')}
        seal=dict(selection=sha(self.fit.job/'selection_before_external.json'),countries=sha(self.fit.job/'country_set_pre_evaluation.json'),
                  target=self.fit.h.frame_hash(c[['person','family','household']]),specs={'|'.join(k):{a:safe(m) for a,m in v.items()} for k,v in self.spec.items()},
                  algorithms={'|'.join(k):safe(v) for k,v in self.alg.items()},clinical={'|'.join(k):safe(v) for k,v in self.clin.items()})
        bind(self.fit.job/'external_predictions_sealed.json',seal)
        for x,prev,info in self.repairs:
            p=h.get_private(Path(x['path'])).set_index(['person','family']).sort_index();r=h.get_private(Path(prev['path'])).set_index(['person','family']).sort_index()
            need(p.index.equals(r.index) and np.nanmax(abs(p[['raw_p2','person_p2']]-r[['raw_p2','person_p2']]).to_numpy())<=1e-4,'reused final differs from historical prediction')

def paired_system(v,arms):
    keys=[k for k in arms if k!='pooled']
    return measures(v,keys) if set(arms)==set(v) and keys else v.copy()
def differences(new,old):
    if not all('delta' in g for g in (new,old)):return {}
    out={k:new[k]-old[k] for k in ('pooled','mean_single','delta')}
    need(np.allclose(out['delta'],out['pooled']-out['mean_single'],atol=1e-12,equal_nan=True),'paired gain decomposition')
    return out
def evaluate(b,stage):
    from results21 import Target,LAYERS
    from auc_cpu21 import WORKERS
    from clinical22 import clinical
    from rules21 import FORMS
    detail=[];contr=[];registry=[];scores={};priorbank={};newbank={};targets={};algrows=[]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        target=Target(b.cn,stage,pool,verify_first=True);targets['China']=target
        def load(m):
            if m['status']!='ok':return {}
            tag=m['digest']
            if tag not in scores:
                p=Path(m['path']);need(sha(p)==tag,'prediction digest');scores[tag]=target.read_scores(b.fit.h.get_private(p))
            return scores[tag]
        def calc(arms,meta):
            bank={};scores1={a:load(v) for a,v in arms.items()}
            for l in LAYERS:
                v={a:r[l] for a,r in scores1.items() if l in r};rr=paired_system(v,arms);bank[l]=rr
                for a in dict.fromkeys([*arms,'pooled','mean_single','best_single','delta','pooled_minus_best',*rr]):
                    row=dict(**meta,layer=l,quantity=a,status='estimated' if a in rr else 'not_estimable',train_people_band=arms.get(a,{}).get('people',''))
                    if a in rr:row.update(summary(rr[a]))
                    if a=='delta' and a in rr:
                        row.update(best_unit=max((j for j in arms if j!='pooled'),key=lambda z:rr[z][0]),reaches_008=bool(rr[a][0]>=.08),reaches_010=bool(rr[a][0]>=.10))
                    detail.append(row)
            return bank
        for k,arms in b.prior.items():
            s,i,r,seed=k;priorbank[k]=calc(arms,dict(scenario=s,input=i,representation=r,seed=seed,version='released baseline; sealed predictions rescored'))
        for k,arms in b.spec.items():
            s,i=k;newbank[k]=calc(arms,dict(scenario=s,input=i,representation=b.final,seed=0,version='V2.2'))
        def compare(a,o,meta):
            for l in LAYERS:
                for k,x in differences(a.get(l,{}),o.get(l,{})).items():contr.append(dict(**meta,layer=l,quantity='change_'+k,**summary(x)))
        for i in ('BDR','BR'):
            for s,oldkey in [('four','A0_databases'),('matched_18','A_country_matched'),('expanded','A_country_matched'),('strong_four','A0_databases')]:
                ky=(s,i)
                if ky not in newbank:continue
                for rep in ('H0','T1'):
                    old=priorbank.get((oldkey,i,rep,0))
                    if old:compare(newbank[ky],old,dict(scenario=s,input=i,against=oldkey+' '+rep,seed=0,units_changed=(s=='expanded')))
                for l,rr in newbank[ky].items():
                    ref=priorbank['A0_databases',i,'H0',0][l]
                    if 'pooled' in rr and 'SHARE' in ref:contr.append(dict(scenario=s,input=i,against='entire original SHARE H0',seed=0,layer=l,quantity='pooled_minus_SHARE',**summary(rr['pooled']-ref['SHARE'])))
            for l in LAYERS:
                tab=load(b.alg[i,'TabPFN']).get(l)
                for algo in ('TabPFN','CatBoost','LightGBM','XGBoost'):
                    arr=load(b.alg[i,algo]).get(l);row=dict(input=i,algorithm=algo,layer=l,metric='AUROC',status='estimated' if arr is not None else 'not estimable')
                    if arr is not None:row.update(summary(arr))
                    algrows.append(row)
                    if arr is not None and tab is not None and algo!='TabPFN':algrows.append(dict(input=i,algorithm='TabPFN minus '+algo,layer=l,metric='paired AUROC difference',**summary(tab-arr)))
        compare(priorbank['A_country_matched','BDR','T1',0],priorbank['A_country_matched','BDR','H0',0],dict(scenario='old 18 H0 to T1',input='BDR',against='same 18 H0',seed=0,units_changed=False))
        seedpairs={}
        for seed in SEEDS:
            o=priorbank['B1_equal_total','BDR','H0',seed];n=priorbank['B1_equal_total','BDR','T1',seed]
            compare(n,o,dict(scenario='500 total H0 to T1',input='BDR',against='same seed H0',seed=seed,units_changed=False))
            for l in LAYERS:
                for k,x in differences(n[l],o[l]).items():seedpairs.setdefault((l,k),[]).append(x)
        for (l,k),arr in seedpairs.items():
            if len(arr)==len(SEEDS):contr.append(dict(scenario='500 total H0 to T1',input='BDR',against='same three seeds',seed='mean of three',layer=l,quantity='change_'+k,**summary(np.mean(arr,axis=0))))
        return detail,contr,algrows,clinical(b,stage)

def finish(fit,dev,cn,sel,up,mark):
    from private_cache import get
    from clinical22 import explanations
    from delivery22 import deliver
    top=Path(__file__).resolve().parent.parent;choice=sel['development']
    b=Bank(fit,dev,cn,choice['final'],choice['strong_single'],top,up);b.predict_all()
    mark('ALL_PLANNED_EXTERNAL_PREDICTIONS_SEALED')
    stage=get('people_CHARLS',columns=['person','stage']).set_index('person',verify_integrity=True).stage.loc[cn.person.unique()]
    result=evaluate(b,stage);mark('FINAL_MODELS_EXPLANATIONS')
    ex,issues=explanations(b)
    delivery=read(fit.pr/'development_outputs.json');delivery['history']+=transfer(cn)
    deliver(b,sel,delivery,result,ex,issues,up)
