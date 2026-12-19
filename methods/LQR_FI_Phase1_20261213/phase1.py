"""Phase 1: sealed predictions and released/previously saved attributions only."""
import json, os, sys, traceback, zipfile, hashlib, io
from pathlib import Path
from datetime import datetime
HERE=Path(__file__).resolve().parent
TOP=HERE.parent
G=TOP/'g18_repair_20261213'
T=TOP/'lqr_fi_FINAL_T1_manuscript'
sys.path.insert(0,str(G))
import operator_repair as op
from operator_repair import read, sha, need
T_ZIP=T/'FINAL_T1_REVIEWED_AGGREGATES.zip'
OUT=HERE/'PHASE1_REVIEWED_ONLY.zip'
def status(s):
    rec=dict(stage=s,as_of=datetime.now().astimezone().isoformat(timespec='seconds'))
    print(s,flush=True)
    (HERE/'STATUS.json').write_text(json.dumps(rec),'utf8')

def check_files():
    need(sha(G/'lock.json')=='e220f8b23b0cd23a75ed2b16f6d08ab28bce14050d45150a386680d411c28399','G18 source')
    need(sha(T_ZIP)==read(T/'RUN_STATUS.json')['sha256']=='29f96c18214c14188841de42ff77408d83b4f81a9fe1a8dc2f5a7908383467ed','T1 evidence')
    need(sha(op.TARGET)==read(G/'run_status.json')['sha256']=='b96cadb4382a6fd6eb96bb28cde1566572ad96c940b5c8edba7617c32e3332e4','G18 evidence')
    old,r1,_,_=op.preflight()
    need(sha(r1.PREVIOUS)==r1.PREVIOUS_SHA,'C9 evidence')
    import researcher_stage as orig, overnight_operator as night
    night.verifies()
    return old,r1,orig,night

def table(archive,name):
    with zipfile.ZipFile(archive) as z:
        return pd.read_csv(io.BytesIO(z.read(name+'.csv')),encoding='utf-8-sig')

def masked_band(n):
    return 'suppressed' if n<10 else '10-99' if n<100 else f'{100*(n//100)}-{100*(n//100)+99}'

def measurement(ctx):
    from g03_coverage import _cells,FORMS
    rows=[]
    data=pd.concat([ctx.dev,ctx.cn.assign(role='external')],ignore_index=True)
    need(data.groupby('person').role.nunique().eq(1).all(),'mixed roles')
    for (db,role),d in data.groupby(['db','role']):
        need(db in FORMS and role in ('external','train','calibrate') and set(d.family)<=set(FORMS[db]),'scope')
        need(not d.duplicated(['person','family']).any() and d.hx_available.isin([0,1]).all()
             and d.groupby('person').hx_available.nunique().eq(1).all(),'history linkage')
        def report(unit,form,k,v):
            n=len(v);a=int(v.sum())
            den,pos,neg,st=_cells(n,a)
            rows.append(dict(source=db,role=role,unit=unit,questionnaire=form,indicator=k,
                             n_band=den,yes_band=pos,no_band=neg,availability=st,
                             approx_percent=5*round(20*a/n) if n>=100 and st!='suppressed' else None))
        report('unique_people','all','prior_response_available',d.drop_duplicates('person').hx_available.eq(1))
        need(d.asinmiss.between(0,np.pi/2+1e-6).fillna(False).all(),'missing response proportion')
        report('unique_people','all','any_included_item_missing',d.asinmiss.gt(0).groupby(d.person).any())
        for form,g in d.groupby('family'):
            report('person_form',form,'any_included_item_missing',g.asinmiss.gt(0))
    return pd.DataFrame(rows)

def scores_all(ctx,store,history,f,r1):
    from aux_replay import KEY,verify,design,matrices,array_hash,ARMS
    from aux_operator import digest
    seal=read(history/'private/sealed_all_aux_predictions.json')
    _,t,q,_=design(ctx)
    need(seal['software']==r1.AUX_LOCK and q[KEY].equals(f[KEY]),'cohort rows')
    common=read(store.path('p_BDR').with_suffix('.json'))['spec']
    ids=table(r1.PREVIOUS,'C9_replay').set_index('specification').fit_id
    for arm in ARMS:
        k='p_'+arm
        need(sha(store.path(k))==seal['value'][k],'archive changed')
        (x,z),_=matrices(ctx.h,t,q,arm)
        spec=dict(common,arm=arm,config=ctx.cfg['BDR' if arm in ('BDR','BD') else 'BR'],
                  training_matrix=array_hash(x),query_matrix=array_hash(z),
                  old_sha=read(store.path(k).with_suffix('.json'))['spec']['old_sha'])
        need(ids[arm]=='aux_'+arm+'_'+digest(spec)[:24],'C9 fit changed')
        p=store.get(k,spec)
        need(p is not None,'missing sealed probability')
        verify(p,q)
        if arm=='BDR':need(np.array_equal(f.BDR_2.to_numpy(),p.p2.to_numpy()),'paired BDR')
        for j in range(3):f[arm+'_'+str(j)]=p['p'+str(j)].to_numpy()
    return f

def draw(d,seed):
    # Each household gets the same resampling multiplicity for all its members.
    if seed==130021:
        from metrics import household_draws
        W=household_draws(d.household.nunique())
    else:
        n=d.household.nunique()
        rng=np.random.default_rng(seed)
        W=np.empty((1001,n),np.int16);W[0]=1
        for i in range(1,1001):W[i]=np.bincount(rng.integers(n,size=n),minlength=n)
    return np.unique(d.household.to_numpy(),return_inverse=True)[1].ravel(),W

def interval(a,decimals):
    x=a[1:];x=x[np.isfinite(x)]
    lo,hi=np.quantile(x,[.025,.975]) if len(x)>=900 else (None,None)
    return dict(estimate=round(float(a[0]),decimals) if np.isfinite(a[0]) else None,
                lower95=round(float(lo),decimals) if lo is not None else None,
                upper95=round(float(hi),decimals) if hi is not None else None,valid=len(x),
                status='estimated' if len(x)>=900 else 'insufficient_support')

def six(y,p,hh,W):
    from gain_eval import auc
    need(np.isin(y,[0,1,2]).all() and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=1e-5),'invalid scores')
    def a(mask,j,s):
        t=(y[mask]==j).astype(int)
        if np.bincount(t,minlength=2).min()<10 or np.unique(hh[mask]).size<10 or not np.isfinite(s).all():
            return np.full(len(W),np.nan)
        return auc(t,s,hh[mask],W)
    all_=np.ones(len(y),bool)
    values=[a(all_,j,p[:,j]) for j in range(3)]
    values.append(np.mean(values,axis=0))
    for j in (1,2):
        mask=(y==0)|(y==j)
        div=p[mask,0]+p[mask,j]
        ratio=np.divide(p[mask,j],div,out=np.full_like(div,np.nan),where=div>0)
        values.append(a(mask,j,ratio))
    return values

def evidence(a,ref,dec):
    row=interval(a,dec)
    est=row['estimate']
    need((pd.isna(ref) and est is None) or
         (est is not None and np.isfinite(ref) and abs(float(a[0])-ref)<=.5000001*10**(-dec)),
         'original point mismatch')
    row['estimate']=None if pd.isna(ref) else float(ref)
    return row

def c9_intervals(f,r1,checkpoint):
    from aux_replay import ARMS
    from companion_metrics import band
    tasks=['low_vs_rest','prefrail_vs_rest','frail_vs_rest','macro_ovr','prefrail_vs_low','frail_vs_low']
    ref=table(r1.PREVIOUS,'C9_auc')
    ix=['role','source','questionnaire','model','task']
    ref=ref[ref.subgroup=='all'].set_index(ix,verify_integrity=True)
    cols=[arm+'_'+str(j) for arm in ARMS for j in range(3)]
    one=f.groupby(['db','split','person'],sort=False)[cols].mean().reset_index().merge(
        f[['db','split','person','household','y']].drop_duplicates(),on=['db','split','person'],validate='one_to_one')
    groups=pd.concat([f,one.assign(family='PERSON')],ignore_index=True).groupby(['split','db','family'])
    rows=[]
    for num,((role,db,form),g) in enumerate(groups,1):
        status(f'A4_FORM_{num}_OF_{len(groups)}')
        def calc():
            need(g.person.is_unique and not g.household.isna().any(),'A4 participant duplicate')
            y=g.y.to_numpy(int)
            hh,W=draw(g,13)
            part=[]
            for arm in ARMS:
                prob=g[[arm+'_'+str(j) for j in range(3)]].to_numpy()
                for task,a in zip(tasks,six(y,prob,hh,W)):
                    key=(role,db,form,arm,task)
                    record=ref.loc[key]
                    part.append(dict(**dict(zip(ix,key)),people_band=record.people_band,**evidence(a,record.AUC,4)))
            return part
        rows.extend(checkpoint(num,calc))
    out=pd.DataFrame(rows)
    need(set(out.set_index(ix,verify_integrity=True).index)==set(ref.index),'C9 role coverage')
    return out

def t1_six(ctx,y,orig):
    from resume_checks import exact_keys,roster
    values=read(orig.PRIVATE/'A2_three_probabilities_sealed.json')
    scope=read(orig.PRIVATE/'session.json')
    need(scope['stage_software']==sha(orig.HERE/'stage_software_lock.json'),'A2 software')
    ref=table(orig.HERE/orig.SAFE,'A2_full_probabilities_CHINA').set_index(['model','unit','task'],verify_integrity=True)
    tasks=['low vs rest','prefrail vs rest','frail vs rest','macro one-vs-rest','prefrail vs low ONLY','frail vs low ONLY']
    people=ctx.cn[['person','household']].drop_duplicates().sort_values('person').set_index('person',verify_integrity=True)
    hh,W=draw(people,130021);rows=[]
    for arm in ('BDR','BR'):
        path=orig.PRIVATE/('A2_'+arm+'.dpapi')
        need(sha(path)==values[arm] and read(path.with_suffix('.json'))==
             dict(scope=scope,seal=ctx.seal,sha256=values[arm]),'A2 seal')
        raw=exact_keys(ctx.h.get_private(path))
        need(roster(raw).equals(roster(ctx.cn)),'A2 keys')
        f=raw.merge(ctx.pool[arm][['person','family','raw_p2','person_p2']],on=['person','family'],validate='one_to_one')
        need(len(f)==len(raw) and np.allclose(f.raw2,f.raw_p2,rtol=0,atol=1e-4) and
             np.allclose(f.personal2,f.person_p2,rtol=0,atol=1e-4),'A2 reproduction')
        need(f.groupby('person')[['personal0','personal1','personal2']].nunique().eq(1).all().all(),'A2 consistency')
        for unit,z,col in [(q,b,'raw') for q,b in f.groupby('family')]+[('person: mean then develop-calibrated',f.drop_duplicates('person'),'personal')]:
            p=z[[col+str(j) for j in range(3)]].to_numpy()
            k=people.index.get_indexer(z.person)
            need((k>=0).all(),'unmatched household')
            for task,a in zip(tasks,six(z.person.map(y).to_numpy(int),p,hh[k],W)):
                target=ref.loc[arm,unit,task]
                rows.append(dict(model=arm,unit=unit,task=task,people_band=target.people_band,**evidence(a,target.AUROC,3)))
    need(len(rows)==len(ref)==36,'A2 rows')
    return pd.DataFrame(rows)

def china_people(ctx,y):
    from literacy_link import verified_literacy
    cn=ctx.cn
    fields=['person','db','household','sex','age','education']
    people=cn[fields].drop_duplicates().sort_values('person').set_index('person',verify_integrity=True,drop=False)
    need(people.index.isin(y.index).all() and len(people)==len(y),'FI coverage')
    people['case']=people.person.map(y).eq(2).astype(int)
    people['risk']=ctx.pool['BDR'].groupby('person').person_p2.first().loc[people.index]
    need(people.risk.between(0,1).all(),'personal risks')
    people['literacy_verified']=verified_literacy(people.reset_index(drop=True)).to_numpy()
    return people

def full_auc(d,version):
    from gain_eval import auc
    from strata import _masks
    hh,W=draw(d,130021 if version=='T1' else 13)
    out=[]
    for axis,level,m in _masks(d):
        group=d.loc[m]
        row=dict(model=version,source=d.db.iloc[0],stratum=axis,level=level,status='insufficient_support')
        t=group.case.to_numpy(int)
        if np.bincount(t,minlength=2).min()>=10 and group.household.nunique()>=10 and (version!='T1' or len(group)>=100):
            row.update(people_band=masked_band(len(group)),**interval(auc(t,group.risk.to_numpy(),hh[m],W),4))
        out.append(row)
    return pd.DataFrame(out)

def a4_strata(f,forms):
    from literacy_link import verified_literacy
    out=[]
    for db,form in forms.items():
        d=f.loc[f.db.eq(db)&f.family.eq(form)&f.split.isin(['test','China'])].copy()
        if db in ('CHARLS','MHAS'):d['literacy_verified']=verified_literacy(d)
        need(d.person.is_unique and d.household.notna().all(),'A4 stratum identity')
        out.append(full_auc(d.assign(case=d.y.eq(2),risk=d.BDR_2),'A4'))
    res=pd.concat(out,ignore_index=True)
    need(len(res)==49,'A4 stratum count')
    return res

def readable(basis,m):
    # Require every non-zero linear combination of released margins to have support >=10.
    a=np.stack(basis+[m],axis=1).astype(float)
    rank=np.linalg.matrix_rank(a)
    if rank==len(basis):return True
    patterns,counts=np.unique(a,axis=0,return_counts=True)
    strong=patterns[counts>=10]
    # Conservative certificate: no new small contrast if frequent cells span all margins.
    if len(strong) and np.linalg.matrix_rank(strong)==rank:
        basis.append(m)
        return True
    if len(patterns)<22:
        from strata import _safe_to_add
        return _safe_to_add(basis,m)
    return False

def cached_groups(ctx,people):
    from resume_sealed_t1 import WORK
    from flows import stable_ids
    from strata import _masks
    from aggregate import SEVEN
    from run_evidence import read as locked_json
    need(sha(WORK/T_ZIP.name)==sha(T_ZIP)==read(WORK/'complete.json')['package'],'previous T1 receipt')
    m=ctx.models['BDR','TabPFN']
    ref=table(T_ZIP,'explanations')
    ref=ref[ref.kind=='feature']
    names=ref.loc[ref.level=='person_calibrated','feature'].tolist()
    ids=list(stable_ids(ctx.cn.person,'people:CHARLS')[:128])
    need(len(ids)==128 and len(names)==len(set(names))==58,'cached scope')
    lookup=ctx.cn.groupby('person',sort=False).indices
    data={s:[] for s in ref.level.unique()}
    for start in range(0,128,4):
        f=WORK/'private'/('shap_'+str(start)+'.dpapi')
        memo=locked_json(f.with_suffix('.json'))
        need(f.resolve()==f and sha(f)==memo['sha'] and memo['model']==m['digest'] and
             memo['lock']==ctx.seal and memo['features']==names,'T1 checkpoint')
        block=ctx.h.get_private(f)
        need(block.person.tolist()==ids[start:start+4],'cached sample order')
        for r in block.itertuples():
            need(list(r.forms)==ctx.cn.iloc[lookup[r.person]].family.tolist() and
                 len(r.forms)==len(r.form_phi),'cached form pairing')
            data['person_calibrated'].append(r.phi)
            for form,v in zip(r.forms,r.form_phi):data[form].append(v)
    for level,values in data.items():
        old=ref[ref.level==level].set_index('feature').loc[names].mean_abs
        a=np.asarray(values,dtype=float)
        need(a.ndim==2 and a.shape[1]==58 and np.isfinite(a).all() and
             np.array_equal([round(float(abs(a[:,j]).mean()),5) for j in range(58)],old.to_numpy()),
             'T1 attribution totals')
    # Only collapse previously stored arrays. No SHAP algorithm, model call or new participant.
    vals=np.abs(np.asarray(data['person_calibrated'])[:,[names.index(k) for k in SEVEN]])
    sample=people.loc[ids]
    masks=list(_masks(sample))
    basis=[np.ones(128,bool)]
    rows=[]
    for axis,l,m in [('overall','all',basis[0])]+masks:
        row=dict(model='T1',source='CHARLS',stratum=axis,level=l,status='insufficient_or_empty')
        if m.sum()>=10:
            row.update(status='complementary_suppression')
            if readable(basis,m):
                v=vals[m].mean(axis=0)
                need(v.sum()>0,'empty contribution')
                row.update(status='estimated',people_band=masked_band(m.sum()),
                           **{'share_'+k:round(float(z),4) for k,z in zip(SEVEN,v/v.sum())})
        rows.append(row)
    return pd.DataFrame(rows)

def clinical(ctx,people):
    from metrics import curve,T as grid,paired_safe
    from clinical22 import capacity
    from run_evidence import read as locked_json
    import local_t1
    m=locked_json(local_t1.JOB/'private/full_BD_TabPFN.json')
    p=Path(m['path'])
    from resume_checks import exact_keys,roster,match_prediction
    need(p.resolve()==p and p.is_relative_to(local_t1.JOB) and
         sha(p)==m['digest']==read(local_t1.JOB/'all_predictions_sealed.json')['models']['BD|TabPFN'],'BD model')
    base=exact_keys(ctx.h.get_private(p));match_prediction(roster(ctx.cn),base)
    probs={'BDR':people.risk.to_numpy(),'BD':base.groupby('person').person_p2.first().loc[people.index].to_numpy()}
    hh,W=draw(people,130021)
    y=people.case.to_numpy()
    released=table(T_ZIP,'clinical')
    D={arm:curve(y,p,hh,W) for arm,p in probs.items()}
    result=[]
    for k,t in enumerate(grid):
        ok=[]
        for arm in probs:
            r=released.query("type=='DCA' and input==@arm and level==@t")
            if r.empty:continue
            a=D[arm][k]['NB']
            result.append(dict(kind='net_benefit',level=t,arm=arm,**evidence(a,r.net_benefit.iloc[0],4)))
            ok.append(arm)
        if len(ok)==2 and paired_safe(y,probs['BDR']>=t,probs['BD']>=t):
            result.append(dict(kind='net_benefit',level=t,arm='BDR-BD',**interval(D['BDR'][k]['NB']-D['BD'][k]['NB'],4)))
    denom=W@np.bincount(hh).astype(float)
    for k in (200,300,500):
        calls={arm:capacity(p,people.index,k) for arm,p in probs.items()}
        a={}
        for arm,select in calls.items():
            r=released.query("type=='capacity' and input==@arm and level==@k")
            if r.empty:continue
            a[arm]=1000*(W@np.bincount(hh,weights=y*select))/denom
            result.append(dict(kind='detected_per_1000',level=k,arm=arm,**evidence(a[arm],r.detected_per_1000.iloc[0],1)))
        r=released.query("type=='capacity' and input=='BDR' and level==@k")
        if len(a)==2 and r.change_detected_per_1000.notna().any() and paired_safe(y,calls['BDR'],calls['BD']):
            result.append(dict(kind='detected_per_1000',level=k,arm='BDR-BD',
                            **evidence(a['BDR']-a['BD'],r.change_detected_per_1000.iloc[0],1)))
    return pd.DataFrame(result)

def local(old,r1,orig,night,job,priv,review,lock):
    global pd,np
    import pandas as pd,numpy as np
    need(read(orig.SITE/'lqr_fi_G18_repair_20261213/released.json')==
         dict(lock=sha(G/'lock.json'),sha256=sha(op.TARGET)),'last approved receipt')
    status('VERIFYING_FROZEN_ROSTERS_NO_MODEL_INFERENCE')
    h,store,history,ctx,scores,forms=op.licensed_inputs(r1,orig,night)
    from operator_models import load_bound,china_labels
    from resume_sealed_t1 import WORK
    states={};files={}
    def step(key,fn):
        status(key)
        try:
            a=fn()
            need(not a.empty and not set(a.columns)&{'person','household','p2','phi','obs','address','ID','y'},'not aggregate')
            need(not a.select_dtypes('number').isin([np.inf,-np.inf]).any().any(),'nonfinite')
            files[key+'.csv']=a.to_csv(index=False,lineterminator='\n').encode('utf-8-sig')
            states[key]='VERIFIED'
        except PermissionError:raise
        except Exception as e:
            (priv/(key+'_local_only.txt')).write_text(traceback.format_exc(),'utf8')
            frames=[fr.lineno for fr in traceback.extract_tb(e.__traceback__) if Path(fr.filename).name=='phase1.py']
            states[key]='UNAVAILABLE_'+type(e).__name__+'_AT_'+str(frames[-1] if frames else 0)
        print(key,states[key],flush=True)
    step('T1_coverage',lambda:measurement(ctx))
    step('A4_subgroups',lambda:a4_strata(scores,forms))
    def china():
        main=load_bound()
        need(main.seal==ctx.seal and main.cn[['person','family','household']].equals(ctx.cn[['person','family','household']]),'China roster')
        y=china_labels(h,main.cn)
        evidence=read(WORK/'private/verified_matching.json')
        need(evidence['science']==main.seal and evidence['people']==len(y)
             and evidence['target_rows']==h.frame_hash(main.cn[['person','family','household']])
             and evidence['target_labels']==h.frame_hash(y.rename('stage').reset_index()),'R32 FI verification')
        return main,y
    try:main,y=china()
    except PermissionError:raise
    except Exception as e:
        (priv/'T1_local_only.txt').write_text(traceback.format_exc(),'utf8')
        states['T1_roster']='UNAVAILABLE_'+type(e).__name__
    else:
        step('T1_three_class',lambda:t1_six(main,y,orig))
        try:people=china_people(main,y)
        except PermissionError:raise
        except Exception as e:
            (priv/'T1_China_linkage.txt').write_text(traceback.format_exc(),'utf8')
            states['T1_personal_keys']='UNAVAILABLE_'+type(e).__name__
        else:
            step('T1_subgroups',lambda:full_auc(people,'T1'))
            step('T1_existing_32blocks',lambda:cached_groups(main,people))
            step('T1_clinical',lambda:clinical(main,people))
    def checkpoint(num,fn):
        p=priv/f'rows_{num:02d}.json'
        if p.exists():
            r=read(p)
            need(r['lock']==lock and r['n']==num,'Checkpoint lock mismatch')
        else:
            r=dict(lock=lock,n=num,data=fn())
            old.write(p,r)
        return r['data']
    step('A4_intervals',lambda:c9_intervals(scores_all(ctx,store,history,scores,r1),r1,checkpoint))
    files['status.json']=json.dumps(dict(modules=states,code=lock,resamples=1000,new_personal_explanations=0,
        training=0,release='restricted to reviewed aggregate tables'),indent=2).encode()
    need(set(files)<={'T1_coverage.csv','A4_subgroups.csv','T1_three_class.csv','T1_subgroups.csv',
                       'T1_existing_32blocks.csv','T1_clinical.csv','A4_intervals.csv','status.json'},'release scope')
    hashes=stage(files,review)
    old.write(priv/'staged.json',dict(lock=lock,hashes=hashes))

def stage(files,review):
    hashes={}
    for k,data in files.items():
        p=review/k
        need(p.resolve()==p and p.parent==review and data,'review path')
        if not p.exists():
            with p.open('xb') as f:f.write(data)
        hashes[k]=hashlib.sha256(data).hexdigest()
        need(sha(p)==hashes[k],'review integrity')
    return hashes

def run():
    if os.name!='nt' or sys.argv[1:] or not(sys.stdin.isatty() and sys.stdout.isatty()):
        print('This stage requires the authorised researcher in the local interactive console.');return 2
    old,r1,orig,night=check_files()
    need(all(os.getenv(k)=='1' for k in old.FLAGS),'Offline mode required')
    lock=sha(Path(__file__))
    need(read(HERE/'lock.json')=={k:sha(HERE/k) for k in ('phase1.py','RUN_PHASE1.cmd')},'software check')
    job=orig.SITE/'LQR_FI_Phase1_20261213'
    priv,review=job/'private',job/'review'
    with night.locked(orig.SITE/'operator.lock',False):
        for p in (job,priv,review):night.ensure_dir(p)
        if OUT.exists():
            need(read(job/'released.json')==dict(lock=lock,sha256=sha(OUT)),'receipt')
            status('RELEASED_AGGREGATES');return 0
        if not (priv/'staged.json').exists():
            try:local(old,r1,orig,night,job,priv,review,lock)
            except Exception:
                (priv/'diagnostic_local_only.txt').write_text(traceback.format_exc(),'utf8')
                raise
        proof=read(priv/'staged.json');hashes=proof['hashes']
        need(proof['lock']==lock and all(Path(k).name==k and sha(r1.require_filepath(review/k,job))==v
             for k,v in hashes.items()),'Review hash mismatch')
        for key,v in read(review/'status.json')['modules'].items():print(key,v)
        status('AWAITING_HUMAN_REVIEW_OF_THIS_BATCH')
        if not old.fresh_y(review,True):
            status('HELD_LOCALLY_REOPEN_TO_REVIEW');return 0
        op.TARGET=OUT
        op.release(old,r1,job,review,hashes,lock)
        status('RELEASED_AGGREGATES')
    return 0

if __name__=='__main__':
    try:sys.exit(run())
    except KeyboardInterrupt:status('PAUSED_REOPEN_SAME_ENTRY');sys.exit(1)
    except Exception as e:
        frames=[str(f.lineno) for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).name=='phase1.py']
        status('STOPPED_'+type(e).__name__+'_LINE_'+'_'.join(frames));sys.exit(1)
