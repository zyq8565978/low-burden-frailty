"""Researcher-started local reanalysis. No participant I/O on import."""
from pathlib import Path
import sys,os,time,json,gc,hashlib,sqlite3
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FULL=ROOT/'FULL_5070'
sys.path[:0]=[str(HERE),str(FULL)]
import run_full as run
from vault import need,safe,Exclusive,encode,digest,Vault,key
from pausecontrol import compute_power

def preflight():
    release,gate,pair,receipt,approved=run.software()
    import integrity
    need(integrity.console(ROOT) is pair,'CONSOLE_BINDING')
    integrity.verify_kit(ROOT)
    integrity.check(ROOT/'CHECK')
    old=integrity.verify_repair(ROOT/'IRT')
    integrity.validate_report(json.loads((ROOT/'CHECK/COLUMN_RESULT_ONLY.json').read_bytes()))
    sys.path.insert(0,str(ROOT/'CHECK'))
    import compare_new as diag,setup5070
    ref,columns=diag.check_package()
    pair.validate_config(ref)
    need(ref['checkpoint_sha256']==setup5070.SHA and (setup5070.ENV/'G18_READY').read_text('ascii')=='GPU_SMOKE_PASS','GPU_ENVIRONMENT')
    sys.path.insert(0,str(ROOT/'algo'))
    return release,gate,pair,receipt,approved,diag,ref,columns,old

def reviewed(args,site,skill,control):
    release,gate,pair,receipt,approved,diag,ref,columns,old=args
    import repair_core as rc, cpu_check, numpy as np
    import setup5070
    path=setup5070.verify_runtime()
    rc.fit_isolated({},ROOT/'sources/lqr_fi_v3/src',ROOT/'IRT/cpu251')
    out=dict(status=cpu_check.STOP,stage='START',blocks=0,forms={},attempts=[],tool=cpu_check.RELEASE)
    baseline=cpu_check.verify_local(pair,diag,ref,columns,old,site,skill,out)
    gate.valid_input(pair,out)
    need(approved==out,'CPU_RESULT_CHANGED')
    control.check()
    import strict_math as sm,profiles,human_train as h,represent_v2 as v,lqr
    folder=Path.cwd()
    need(folder.resolve()==folder and folder.parent==site and folder.name.startswith('run_') and
         Path(lqr.__file__).resolve()==folder/'lqr_fi_v3/src/lqr.py' and
         Path(v.__file__).resolve()==folder/'lqr_fi_joint_gain_v2_representation/represent_v2.py' and
         h.ROOT==folder/'lqr_fi_v4_mhas_family_r1','WORKSPACE')
    pair.console()
    info=np.lib.introspect.opt_func_info(func_name='^(log|exp)$',signature='float64')
    need(all(info[k]['dd']['current']=='AVX2' for k in ('exp','log')),'VECTOR_POLICY')
    t,q,xt,xq,y,cats,names=baseline
    idx,pick=pair.select(t,q)
    sm.require_all(ref['checks'],pair.fingerprint(t,q,xt,xq,y,cats,idx,pick))
    with profiles.scoring_threads(sm.MODE):
        now=sm.current(folder,old)
        hist=sm.history(folder)
        tx=sm.checked_matrix(t,xt,names,now,hist)
        qx=sm.checked_matrix(q,xq,names,now,hist)
    sm.require_all(ref['checks'],pair.fingerprint(t,q,tx,qx,y,cats,idx,pick))
    need(sm.STATE['all_current'] and sm.STATE['history'] and sm.STATE['reference_fits']==sm.STATE['exact_fits']==37
         and sm.STATE['retained_missing']==1,'MEASUREMENT_REPLAY')
    control.check()
    return (t,q,tx,qx,y,cats,names),now,hist,path

class ReadOnly(Vault):
    def __init__(self,folder,tag):
        self.db=safe(folder/'state.db')
        self.tag=tag
        need(self.db.is_file() and safe(folder/'initialized.v1').is_file(),'MISSING_A4_STORE')
    def __enter__(self):
        self.con=sqlite3.connect(self.db.as_uri()+'?mode=ro',uri=True,isolation_level=None)
        try:
            self.con.execute('PRAGMA trusted_schema=OFF')
            self.con.execute('PRAGMA temp_store=MEMORY')
            self.con.execute('PRAGMA query_only=ON')
            self.con.execute('BEGIN')
            need(self.con.execute('PRAGMA integrity_check').fetchall()==[('ok',)] and
                 self.read('origin')=={'schema':1} and 'complete' in self.keys(),'A4_COMPLETE')
            return self
        except BaseException:
            self.con.close()
            raise
    def __exit__(self,*exc):self.con.close()
    def save(self,*args,**kwargs):raise RuntimeError('READ_ONLY')

def a4_release():
    # Original launch policy must still be in effect for all four release checks.
    sys.path.insert(0,str(ROOT/'GROUP_128'))
    import integrity12
    return integrity12.check()

def companion(args,verified,control,releases):
    release12,release11,legacy=releases
    import torch,numpy as np,engine_full as eng,group_flow as flow,aggregate as agg,study
    import audit12,group_report
    from importlib.metadata import version
    release,gate,pair,receipt,approved,diag,ref,columns,old=args
    t,q,xt,xq,y,cats,names=verified
    idx,pick=pair.select(t,q)
    actual=pair.fingerprint(t,q,xt,xq,y,cats,idx,pick)
    need(tuple(names)==agg.NAMES and actual==ref['checks'],'A4_BINDING')
    order=eng.population(q)
    bg=xt[pick]
    blocks=eng.plan(q,xq,bg,order,control)
    need(len(blocks)==840 and {k:len(v) for k,v in order.items()}==
         {'HRS':1066,'ELSA':973,'MHAS':1270,'SHARE':6501,'CHARLS':3586},'A4_NOT_FULL')
    runtime=dict(software=release,reference=digest(encode(ref)),inputs=actual,background=pair.ah(pick),
                 device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
                 python=list(sys.version_info[:3]),tabpfn=version('tabpfn'),backend='RTX5070_DEFAULT',
                 numpy=np.__version__,blas='Haswell',policy='AVX2_MEAS_24_2',plan=[b.calls for b in blocks])
    tag=eng.bind(release,runtime,order,xt,xq,y,cats)
    def never(*_):raise RuntimeError('NO_A4_INFERENCE')
    def notify(*_):pass
    outputs=[];summary=[]
    with ReadOnly(safe(Path(os.environ['LOCALAPPDATA'])/'LQR_G18_5070_FULL_V1'),tag) as db:
        need(flow.progress(db.keys(),len(blocks))==(840,0),'A4_UNFINISHED')
        flow.plan(db,len(blocks),legacy,release12)
        traced=audit12.Audit(db,None,release11,release12)
        result=flow.calculate(q,xq,bg,order,blocks,idx,ref['native'],never,traced,control,notify,legacy,release12)
        traced.verify_total(result['summary']['calls'])
        accepted=safe(ROOT/'GROUP_128/G18_NEW_PC_GROUP_AGGREGATES_ONLY.zip').read_bytes()
        need(digest(accepted)=='3ca9c68b1d93f774a1239b522a37556dfbae0aabae10380eab3a10541c380b96'
             and group_report.export_bytes(result)==accepted,'A4_EXPORT_MISMATCH')
        for s in ('HRS','ELSA','MHAS','SHARE','CHARLS'):
            controls=[db.read(key('block',j)) for j,b in enumerate(blocks) if b.db==s]
            ix=np.concatenate([d['rows'] for d in controls])
            need(np.array_equal(ix,order[s]),'A4_PERSON_ORDER')
            phi=np.concatenate([d['phi'] for d in controls])
            outputs.append(study.panel(s,q.iloc[ix],phi,xq[ix]))
            summary.append((s,phi))
    pooled={k:np.concatenate([p[k] for p in outputs[:4]]) for k in ('phi','x','age','sex','education')}
    pooled.update(title='Overseas pooled',pooled=True)
    overseas=np.concatenate([phi for _,phi in summary[:4]])
    need(overseas.shape==(9810,58),'OVERSEAS_COVERAGE')
    study.report('A4',[pooled]+outputs,[('Overseas pooled',overseas)]+summary,dict(model='A4 companion only',people=13396,blocks=840,
                 note='Five representative forms, uncalibrated, separate from T1. Overseas pool is descriptive.',
                 unit='probability',auc='not evaluated in this run'),{},control)

def main_matrices(ref,now,hist):
    import numpy as np,pandas as pd,history_rebuild as hr,strict_math as sm,human_train as h,aggregate as agg
    def rows(db):
        q=h.records(db)
        d=q[h.valid_scope(q)].reset_index(drop=True)
        cols=['person','family','household','db','role',*h.B,*h.D]
        z=d[cols].copy()
        ix=now.index.get_indexer(pd.MultiIndex.from_frame(z[sm.KEY]))
        ih=hist.index.get_indexer(pd.MultiIndex.from_frame(z[['db','person']]))
        need((ix>=0).all() and (ih>=0).all() and not z.duplicated(['person','family']).any(),'T1_KEY_JOIN')
        z[sm.MEAS]=now.iloc[ix][sm.MEAS].to_numpy(float)
        return pd.concat([z,hist.iloc[ih].reset_index(drop=True)],axis=1)
    dev=pd.concat([rows(s) for s in hr.SOURCES],ignore_index=True)
    dev['nation']=hr._countries(dev)
    dev=dev.loc[dev.nation.isin(ref['units'])].reset_index(drop=True)
    tr,ca=[dev[dev.role.eq(r)].reset_index(drop=True) for r in ('train','calibrate')]
    cn=rows('CHARLS').assign(role='external')
    need(set(tr.nation)==set(ref['units']) and len(set(tr.nation))==18 and len(tr)+len(ca)==len(dev)
         and 22200<=tr.person.nunique()<22300 and 97000<=len(tr)<97100 and
         5800<=ca.person.nunique()<5900 and 25200<=len(ca)<25300,'T1_DEVELOPMENT_ROLES')
    for a,b in ((tr,ca),(tr,cn),(ca,cn)):
        for k in ('person','household'):
            need(set(a[k]).isdisjoint(b[k]) and not a[k].isna().any() and not b[k].isna().any(),'T1_ROLE_LEAK')
    import bridge
    bridge.layout(cn)
    xs,cats,prep=h.matrices(tr,[ca,cn],'BDR',True)
    hx=sorted(k for k in tr if k.startswith('hx_') and
              (tr[k].nunique(dropna=True)>1 or (tr[k].notna().any() and tr[k].isna().any())))
    names=tuple(prep['columns']+hx)
    need(names==agg.NAMES,'T1_SCHEMA')
    xt,xc,xq=[np.column_stack((x,z[hx].to_numpy(float))) for x,z in zip(xs,[tr,ca,cn],strict=True)]
    return tr,ca,cn,xt,xc,xq,cats,names

def primary(args,now,hist,path,proof,control,*,recovery=False):
    import bridge,study,path_core,setup5070,numpy as np, pandas as pd,human_train as h,history_rebuild as hr
    from tabpfn import TabPFNClassifier
    ref=args[6]
    tr,ca,cn,xt,xc,xq,cats,names=main_matrices(ref,now,hist)
    cfg=ref['cfg']
    devlab=h.labels(tr.person.unique(),hr.SOURCES)
    cy=h.labels(ca.person.unique(),hr.SOURCES)
    need(set(devlab)==set(cy)=={0,1,2},'DEVELOPMENT_STAGE')
    need(proof['roster']==bridge.roster(cn,bytes.fromhex(proof['salt'])),'CHINA_ROSTER')
    print('T1 | 18 国原始训练及校准名单已复原。核对全部 32 个成员及拟合指纹。',flush=True)
    def build():
        m=TabPFNClassifier(n_estimators=cfg['n_estimators'],random_state=13,ignore_pretraining_limits=True,
            inference_config={'SUBSAMPLE_SAMPLES':cfg['context_rows']},model_path=path,device='cuda',n_jobs=1,
            fit_mode='fit_preprocessors',categorical_features_indices=cats,
            average_before_softmax=cfg['average_before_softmax'],softmax_temperature=cfg['softmax_temperature'],
            balance_probabilities=False)
        m.fit(xt,tr.person.map(devlab).to_numpy(dtype=int))
        need(list(m.classes_)==[0,1,2],'THREE_CLASSES')
        import core41
        fit=core41.support(m,tr,cfg,setup5070.SHA)['fitted_core_sha256']
        return m,fit
    def complete(m,fit):
        bridge.verify_fit(proof,cn,fit,setup5070.SHA)
        control.check()
        def predict(x):return path_core.native_predict(m,x)
        print('T1 | 拟合指纹吻合。复算开发校准与中国全部题组概率，核对后才进入 SHAP。',flush=True)
        cp=predict(xc)
        control.check()
        raw=predict(xq)
        offset=h.calibrator(h.means(ca,cp),cy)
        pred=study.score_frame(cn,raw,offset)
        bridge.verify_values(proof,cn,pred)
        control.check()
        # Freeze predictions before the first target outcome is used.
        token=digest(encode([fit,proof['checksum'],study.frame_digest(cn),study.array_digest(xq),
                            study.array_digest(xt),study.array_digest(xc)]))
        with Vault(Path(os.environ['LOCALAPPDATA'])/'LQR_T1_FULL_CROSS_SEAL_v1',token) as store:
            if 'scores' in store.keys():
                original=store.read('scores')
                study.compare_direct(cn,pred,study.score_frame(cn,np.asarray(original['raw']),original['offset']))
            else:store.save('scores',dict(raw=raw.tolist(),offset=offset.tolist()))
        from private_cache import get
        from pathlib import Path as P
        base=P.cwd()
        source=safe(base/'lqr_fi_v3/private/people_CHARLS.dpapi')
        expected=json.loads((base/'reconstruction_receipts/CHARLS_base.json').read_bytes())
        need(hashlib.sha256(source.read_bytes()).hexdigest()==expected['local_assets'][source.name],'TARGET_CACHE')
        labels=get('people_CHARLS',columns=['person','stage']).set_index('person',verify_integrity=True).stage.loc[cn.person.unique()]
        bridge.verify_labels(proof,cn,labels)
        study.study(cn,tr,xt,xq,names,offset,predict,raw,labels,fit,'CROSS',control)
    if recovery:
        import fit_replay
        with fit_replay.matched(control,proof,cn,setup5070.SHA,build) as verified:
            return complete(*verified)
    return complete(*build())

def run_mode(mode,control):
    args=preflight()
    pair=args[2]
    pair.console()
    releases=a4_release() if mode in ('both','companion') else None
    def render_a4(a,v,c):return companion(a,v,c,releases)
    import bridge
    proof=None
    need(mode in ('both','primary','recover','companion'),'T1_MODE')
    if mode in ('primary','recover'):
        file=safe(HERE/'T1_REFERENCE.json')
        if not file.is_file():
            print('需要先在旧机生成 T1_REFERENCE.json，放在',HERE)
            return 3
        need(file.stat().st_size<5_000_000,'REFERENCE_SIZE')
        data=file.read_bytes()
        proof=json.loads(data)
        bridge.validate(proof)
        need(data==bridge.code_bytes(proof),'REFERENCE_ENCODING')
        print('T1 | 仅信任本人从旧机离线取回的文件。请与旧机核对以下 SHA-256 校验码。',flush=True)
        print(hashlib.sha256(data).hexdigest())
        if mode=='recover':
            print('仅运行 T1。保留五队列图。使用同一训练集、模型和种子，最多核对 9 组数学库线程设置。')
            print('拟合指纹完全一致后才核对逐人预测。不会选择表现最好的模型。')
            print('本次确认包括自动保存本机内部审核图表。图含个人散点，表含准确人数。请勿外发。')
        print('单次确认包括按原划分重建模型，逐人核对旧预测，冻结预测后使用中国结局，核验通过后运行全部 898 块。')
    elif mode=='both':
        print('一次确认，两项任务。先只读 A4 已完成的 840 块，保存五队列图。')
        print('再读取本人从原环境取回的 T1_REFERENCE.json。若尚未送达，程序将等候文件并自动接续。')
        print('T1 按原角色复原 18 国模型，逐人核对预测、封存后使用中国结局，全部通过后计算 898 块。')
        print('本次确认同时允许自动在 %LOCALAPPDATA% 下的 LQR_T1_FIGURES 保存两套内部审核图和汇总表。')
        print('图包含逐人散点，表含准确人数。不得直接分享。个人底表和断点仅留本机加密存储。')
        file=safe(HERE/'T1_REFERENCE.json')
        if file.is_file() and file.stat().st_size<5_000_000:
            print('请与旧机核对校验码 SHA-256',hashlib.sha256(file.read_bytes()).hexdigest())
        else:print('请将核对过的校验文件放在',file)
    else:
        print('A4 | 只读既有 840 块，生成另列的五队列图。不启动 SHAP 或 T1，不读取中国评价结局。')
    print('请本人断网，确认获准使用本机原研究资料与本地加密断点，目录不共享、不同步。按 Ctrl+C 一次请求暂停。')
    if not pair.confirm('请确认已断网、授权本机运行并按上述范围保存。' if mode in ('both','recover') else 'Offline operator only. Proceed?'):return 3
    site=safe(Path(os.environ['LOCALAPPDATA'])/'LQR_G18_5070_TIMING')
    skill=Path(os.environ.get('PIG_SKILL_DIR',Path.home()/'.codex/skills/seven-aging-pig-skill')).resolve()
    with Exclusive(site/'bench.lock',existing=True),compute_power():
        verified,now,hist,path=reviewed(args,site,skill,control)
        gc.collect()
        os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1,user_api='blas'):
            if mode=='both':
                import batch_local
                return batch_local.run_all(args,verified,now,hist,path,control,render_a4,primary)
            if mode=='recover':
                import fit_replay
                return fit_replay.run(control,primary,args,now,hist,path,proof)
            if mode=='primary':primary(args,now,hist,path,proof,control)
            else:render_a4(args,verified,control)
    return 0
