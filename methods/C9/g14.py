"""Only the 100 frozen BDR splits. Restore when available; recompute at most once per missing split."""
from pathlib import Path
import gc,json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def run(ctx,store):
    import researcher_stage as first, overnight_operator as night
    import overnight_models as m
    from operator_models import china_labels
    from core41 import factory
    from local_models import torch
    from companion_metrics import safe,band
    h=ctx.h;d=ctx.dev.reset_index(drop=True);cn=ctx.cn.reset_index(drop=True);base=m.base_roles(d)
    seeds,_=m.settings(first.TOP);oldlock=night.verifies()
    receipt=json.loads((night.PRIVATE/'A5_sealed.json').read_text('utf8'))
    assert receipt['software']==oldlock
    rows=[];flows=[];members=[]
    for pos,seed in enumerate(seeds,1):
        key=f'A5_{seed}_BDR_TabPFN'
        meta=json.loads((night.PRIVATE/(key+'_done.json')).read_text('utf8'))
        pool,q=m.design(d,cn,m.repeat_roles(d,base,seed))
        s=meta['signature']
        if any((s['train']!=h.frame_hash(pool[m.KEY]),s['test']!=h.frame_hash(q[m.KEY+['evaluation']]),s['config']!=ctx.cfg['BDR'],s['weight']!=ctx.weight,s['lock']!=ctx.seal,s['software']!=oldlock, receipt['value'][key]!=meta['hash'])):raise ValueError('Frozen A5 design differs')
        if meta['hash'] is None:
            flows.append(dict(seed=seed,status=meta['status']));continue
        path=night.PRIVATE/(key+'.dpapi')
        if first.sha(path)!=meta['hash']:raise ValueError('Prior A5 bank changed')
        old=h.get_private(path); cache='C9_G14_'+str(seed);spec=dict(prior=meta['hash'],signature=s,version='v1')
        z=store.get(cache,spec)
        if z is None:
            if {'p0','p1','p2'}<=set(old):
                ar=old[['p0','p1','p2']].to_numpy();action='restore all probabilities'
            else:
                if list(old.columns)!=['score']:raise ValueError('Unexpected historical probability format')
                (xt,xq),cat=m.matrix(h,pool,q,'BDR',True);alg=factory(ctx.cfg['BDR'],cat)
                yy=pool.person.map(h.labels(pool.person.unique(),ctx.sources)).to_numpy(int);alg.fit(xt,yy)
                if list(alg.classes_)!=[0,1,2]:raise ValueError('class order')
                ar=h.predict(alg,xq,True);del alg,xt,xq;gc.collect();torch.cuda.empty_cache();action='same frozen fit replay; historic cache retained only p_frail'
            z=q[m.KEY].copy();z[['p0','p1','p2']]=ar;z['action']=action
            if not np.isfinite(ar).all() or not np.allclose(ar.sum(1),1,atol=1e-5) or np.max(abs(ar[:,2]-old['score' if 'score' in old else 'p2'].to_numpy()))>1e-4:raise ValueError('Previous BDR p_frail not reproduced')
            store.put(cache,z,spec)
        if not z[m.KEY].equals(q[m.KEY]):raise ValueError('BDR seed roster mismatch')
        flows.append(dict(seed=seed,status=z.action.iloc[0]));members.append((seed,cache,spec))
        print('G14 verified',pos,'of',len(seeds),flush=True)
    if members:store.seal('C9_G14_ALL',[v[1] for v in members])
    yc=china_labels(h,cn)
    for seed,key,spec in members:
        _,q=m.design(d,cn,m.repeat_roles(d,base,seed))
        z=store.get(key,spec)
        ye=h.labels(q.loc[q.evaluation.eq('overseas test'),'person'].unique(),ctx.sources)
        labs=pd.concat((ye,yc))
        q=q[['db','family','evaluation','person']].copy();q[['p0','p1','p2']]=z[['p0','p1','p2']].to_numpy()
        q['y']=q.person.map(labs)
        if q.y.isna().any():raise ValueError('Seed labels not aligned')
        for (area,db,fam),g in q.groupby(['evaluation','db','family']):
            for j in range(3):
                y=g.y.eq(j);v=roc_auc_score(y,g['p'+str(j)]) if safe(y) else None
                rows.append(dict(seed=seed,evaluation=area,source=db,questionnaire=fam,task=['low_vs_rest','prefrail_vs_rest','frail_vs_rest'][j],people_band=band(len(g)),AUROC=None if v is None else round(v,5)))
    return {'C9_stability.csv':rows,'C9_stability_status.csv':flows}
