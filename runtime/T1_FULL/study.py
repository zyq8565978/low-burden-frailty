"""Shared T1 study. Keep raw tables and all block contents in memory / DPAPI only."""
from pathlib import Path
import json,os,io,csv,time,hashlib
import numpy as np
import pandas as pd
from scipy.special import softmax
from bridge import FORMS,KEY,layout,need,code_bytes,sha
from vault import Vault,private_dir,safe,key,prefix
from path_core import make_plan,compute
from evaluate import assess,check_metrics
import aggregate

HERE=Path(__file__).resolve().parent
COLUMNS=tuple(aggregate.NAMES)
CURRENT=slice(11,18)
def array_digest(x):
    x=np.ascontiguousarray(x)
    need(x.dtype.kind in 'biuf','MATRIX_TYPE')
    h=hashlib.sha256(code_bytes([x.dtype.str,x.shape]))
    h.update(memoryview(x).cast('B'))
    return h.hexdigest()

def frame_digest(d):
    return sha(code_bytes(d[KEY].to_numpy().tolist()))

def score_frame(cn,raw,off):
    layout(cn)
    raw=np.asarray(raw,float)
    need(raw.shape==(len(cn),3) and np.isfinite(raw).all() and np.min(raw)>=0 and np.max(raw)<=1 and
         np.allclose(raw.sum(1),1,rtol=0,atol=1e-5),'PREDICTION_FORMAT')
    need(np.shape(off)==(2,) and np.isfinite(off).all(),'OFFSET_FORMAT')
    mu=pd.DataFrame(raw,index=cn.person).groupby(level=0,sort=False).mean()
    scores=pd.Series(softmax(np.log(np.clip(mu.to_numpy(),1e-8,1))+np.r_[0.,off],axis=1)[:,2],index=mu.index)
    return cn[KEY].reset_index(drop=True).assign(raw_p2=raw[:,2],person_p2=cn.person.map(scores).to_numpy())

def compare_direct(cn,pred,old):
    layout(cn)
    need(len(pred)==len(old)==len(cn) and all(t[KEY].reset_index(drop=True).equals(cn[KEY].reset_index(drop=True)) for t in (pred,old)),'REFERENCE_KEYS')
    cols=['raw_p2','person_p2']
    gap=np.abs(pred[cols].to_numpy(float)-old[cols].to_numpy(float))
    need(np.isfinite(gap).all() and gap.max()<=1e-4,'REFERENCE_TOLERANCE')
    return float(gap.max())

def panel(title,frame,phi,x,auc=None,**kw):
    need(len(frame)==len(phi)==len(x) and not frame.person.duplicated().any(),'PANEL_PERSON')
    return dict(title=title,phi=phi[:,CURRENT],x=x[:,CURRENT],auc=auc or {},
                **{k:pd.to_numeric(frame[k],errors='raise').to_numpy(dtype=float,na_value=np.nan)
                   for k in ['age','sex','education']},**kw)

def report(kind,panels,features,meta,tables,control):
    from paper_figures import render
    control.check()
    print('正在制作全体蜂群图与分层贡献图。所有散点仅用于本机审核。',flush=True)
    files,rows=render(panels)
    def to_csv(df):return df.to_csv(index=False,lineterminator='\n',float_format='%.12g').encode('utf-8-sig')
    files.update(tables)
    files['Figure4_SHAP.csv']=to_csv(pd.DataFrame(rows))
    records=[]
    for title,phi in features:
        a=np.abs(phi).mean(axis=0)
        need(np.isfinite(phi).all() and phi.shape[1]==58 and a.sum()>0,'FEATURE_SUMMARY')
        for j,name in enumerate(COLUMNS):
            records.append(dict(panel=title,feature=name,n=len(phi),mean_abs=float(a[j]),
                            mean_signed=float(phi[:,j].mean()),share_58=float(a[j]/a.sum())))
    files['SHAP_58.csv']=to_csv(pd.DataFrame(records))
    files['analysis.json']=json.dumps(meta,allow_nan=False,indent=2,ensure_ascii=False).encode('utf8')
    control.check()
    if hasattr(control,'save_review'):
        return control.save_review(kind,files)
    home=private_dir(Path(os.environ['LOCALAPPDATA'])/'LQR_T1_FIGURES')
    print('仅本机可见。图中含逐人散点，表中含准确计数。请勿直接分享或同步。')
    print('按 Y 将审核图和统计表保存到本机专用文件夹（无逐行底表）。其他键仅保留加密断点。',flush=True)
    import msvcrt
    if msvcrt.getwch().lower()!='y':
        print('LOCAL_ONLY | 已保留加密计算结果，未导出图表。');return
    out=private_dir(home/(kind+'_'+time.strftime('%Y%m%d_%H%M%S')))
    for name,content in files.items():
        need(Path(name).name==name and name.endswith(('.pdf','.png','.csv','.json')),'REPORT_NAME')
        with safe(out/name).open('xb') as f:f.write(content)
    print('LOCAL_FIGURES_READY',out,flush=True)

def check_block(result,block,pred):
    gaps=[]
    need(len(result)==len(block),'INCOMPLETE_BLOCK')
    for (pid,ix),row in zip(block,result,strict=True):
        need(row['ix']==ix.tolist(),'BLOCK_INDEX')
        a,b,lo,hi,lf,hf=[np.asarray(v,dtype=float) for v in row['v']]
        need(a.shape==(58,) and b.shape==(len(ix),58) and lo.shape==hi.shape==()
             and lf.shape==hf.shape==(len(ix),) and np.isfinite(a).all() and np.isfinite(b).all()
             and abs(a.sum()-hi+lo)<1e-8 and np.max(abs(b.sum(1)-hf+lf))<1e-8,'LOCAL_ADDITIVITY')
        gaps += [float(np.max(np.abs(hf-pred.raw_p2.to_numpy()[ix]))),float(abs(hi-pred.person_p2.iat[ix[0]]))]
    need(np.isfinite(gaps).all(),'ENDPOINT')
    return max(gaps)

def study(cn,tr,xt,xq,names,offset,predict,raw,labels,fit,route,control):
    layout(cn)
    need(tuple(names)==COLUMNS and tuple(names[CURRENT])==tuple(aggregate.SEVEN),'FEATURE_ORDER')
    cn=cn.reset_index(drop=True)
    pred=score_frame(cn,raw,offset)
    metrics,tables,aucs=assess(cn,raw,offset,labels)
    check_metrics(metrics)
    print('T1_REFERENCE_PASS | 3,589 人，7,169 份题组记录，五项 AUROC 均已核对。',flush=True)
    bg,blocks=make_plan(tr,xt,cn,xq)
    need(len(blocks)==898 and sum(map(len,blocks))==3589,'T1_BLOCK_COVERAGE')
    personal=np.zeros((len(cn),58))
    forms=np.zeros_like(personal)
    done=np.zeros(len(cn),dtype=bool)
    tag=sha(code_bytes(['T1-full-v1',route,fit,frame_digest(tr),frame_digest(cn),
          [array_digest(v) for v in (xt,xq,bg,offset,raw,labels.loc[cn.person].to_numpy(int))],
          sha((HERE/'path_core.py').read_bytes()),sha((HERE/'study.py').read_bytes())]))
    seconds=0.;worst=0.
    path=Path(os.environ['LOCALAPPDATA'])/('LQR_T1_FULL_'+route+'_v1')
    control.check()
    with Vault(path,tag) as db:
        saved=prefix(db.keys(),'block',len(blocks))
        need(len(db.keys())==saved,'UNEXPECTED_SLOTS')
        print('T1_RESUME | 已存',saved,'/ 898 块。每块至多4人，不删减任何题组。',flush=True)
        for i,block in enumerate(blocks):
            control.check()
            slot=key('block',i)
            if i<saved:part=db.read(slot)
            else:
                start=time.perf_counter()
                z=compute(block,xq,bg,offset,predict)
                part=dict(result=[dict(ix=ix.tolist(),v=[np.asarray(v).tolist() for v in z[pid]]) for pid,ix in block],
                          seconds=time.perf_counter()-start)
            gap=check_block(part['result'],block,pred)
            need(gap<=1e-4,'T1_SHAP_ENDPOINT_VS_FINAL_MODEL')
            worst=max(worst,gap)
            if i>=saved:db.save(slot,part)
            seconds+=part['seconds']
            for d in part['result']:
                ix=d['ix']
                need(not done[ix].any(),'OVERLAPPING_BLOCKS')
                personal[ix]=d['v'][0]
                forms[ix]=d['v'][1]
                done[ix]=True
            if i>=saved and (i<8 or i==saved or (i+1)%5==0 or i+1==len(blocks)):
                remain=seconds*(len(blocks)-1-i)/(i+1)/3600
                print(f'T1_SAVED | {i+1}/898 块 | 已存 {min(4*(i+1),3589)}/3589 人 | 按本机有效块速约剩 {remain:.2f} 小时',flush=True)
    need(done.all(),'INCOMPLETE_PEOPLE')
    panels=[];features=[]
    for fam,name,title in zip(FORMS,('affect','somatic'),('Affect','Somatic')):
        sel=cn.family.eq(fam).to_numpy(bool)
        panels.append(panel(title,cn[sel],forms[sel],xq[sel],aucs[name]))
        features.append((title,forms[sel]))
    first=~cn.person.duplicated()
    xp=pd.DataFrame(xq).groupby(cn.person,sort=False).mean().loc[cn.person[first]].to_numpy()
    title='Person · calibrated'
    panels.append(panel(title,cn[first],personal[first],xp,aucs['person_calibrated'],
                        x_note='For person-level scores, colours show the mean of available form values.'))
    features.append((title,personal[first]))
    meta=dict(model='T1-BDR',site='CHARLS',route=route,all_people=3589,form_records=7169,
              auc=metrics,posterior_calibration='development class offsets after personal means',
              per_person_approved=True,permutation_paths=4,background_pool=32,donors=2,blocks=898,
              max_path_endpoint_gap=worst,seconds=seconds,shap_unit='probability',
              approximation='interventional permutation, both directions for each of two training backgrounds',
              sharing='internal review only')
    print('T1_FULL_PASS | 898 块全部通过。',flush=True)
    report('T1',panels,features,meta,tables,control)
