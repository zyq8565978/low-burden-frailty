"""A7: genuine two-stage weight updates in the A4 reserved households; no selection in China."""
import gc,json,time
import numpy as np
import pandas as pd
from overnight_models import ARMS,KEY,band,base_roles,design,ranked,require,matrix,measures,reference

def choose(homes,fraction):
    return {s for _,g in homes.groupby('db') for s in ranked(g.household,'A7-training-budget-13')[:max(1,round(g.household.nunique()*fraction))]}

def adapt(ctx,g,ev):
    import torch
    import torch.nn.functional as F
    from native_ft_math import dev_parity,sample,prep,configs,logits,stratified_stop
    from aux_next import aux_matrices
    ev=stratified_stop(ev.reset_index(drop=True)).sort_values(['db','person','family']).reset_index(drop=True);g=g.reset_index(drop=True)
    (x,xs),cat=aux_matrices(ctx.h,g,[ev],'R_language')
    idx=list(g.groupby('person',sort=False).indices.values());gh=g.household.to_numpy()[[v[0] for v in idx]]
    ys=ev.stage.to_numpy(int);yy=g.stage.to_numpy(int);rng=np.random.default_rng(13)
    require(set(yy)=={0,1,2} and set(ys)=={0,1,2},'fixed development subset lacks a class')
    torch.manual_seed(13);torch.cuda.manual_seed_all(13)
    def support(y):
        for _ in range(60):
            ix=sample(gh,idx,128,rng)
            if len(np.unique(y[ix]))==len(np.unique(y)):return ix
        raise ValueError('fixed development pool lacks a viable class-complete episode')
    vc=support(yy);iq=sample(gh,idx,48,rng,g.household.to_numpy()[vc])
    model,cfg,ic,par=dev_parity(x[vc],yy[vc],x[iq],cat)
    stats=[];start=time.monotonic()
    for nc in (2,3):
        y=(yy==2).astype(int) if nc==2 else yy;ey=(ys==2).astype(int) if nc==2 else ys
        cs=configs(ic,nc,128,np.random.default_rng(13+nc));batch=prep(x[vc],y[vc],xs,cat,cs[0],13,ic)
        best=None;bestloss=np.inf;bad=0;opt=torch.optim.AdamW(model.parameters(),lr=1e-5,weight_decay=.01)
        for step in range(1,129):
            ix=support(y);iq=sample(gh,idx,48,rng,g.household.to_numpy()[ix])
            ep=prep(x[ix],y[ix],x[iq],cat,cs[(step-1)%32],13+step,ic)
            model.train();opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(logits(model,ep,nc),torch.as_tensor(y[iq],device='cuda',dtype=torch.long))
            require(bool(torch.isfinite(loss)),'nonfinite training loss');loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            require(bool(torch.isfinite(grad)),'nonfinite gradient');opt.step()
            if step%16:continue
            model.eval()
            with torch.inference_mode():
                ll=[logits(model,(batch[0],batch[1],batch[2][j:j+192],batch[3],batch[4]),nc).softmax(1).cpu().numpy() for j in range(0,len(ev),192)]
            prob=pd.DataFrame(np.vstack(ll),index=ev.person).groupby(level=0).mean()
            me=ev[['person','db']].assign(ey=ey).drop_duplicates('person').set_index('person').loc[prob.index]
            nll=-np.log(np.clip(prob.to_numpy()[np.arange(len(me)),me.ey.to_numpy(int)],1e-12,1))
            obj=float(pd.Series(nll,index=me.index).groupby(me.db).mean().mean())
            if obj<bestloss-.0001:bestloss=obj;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};beststep=step;bad=0
            else:bad+=1
            if bad>=3:break
        require(best is not None,'no finite stopping checkpoint');model.load_state_dict(best)
        stats.append(dict(classes=nc,updates=step,best_step=beststep,development_loss=bestloss))
    trained=dict(state_dict=model.cpu().state_dict(),config=cfg.__dict__)
    return trained,dict(gradient_people=band(g.person.nunique()),monitor_people=band(ev.person.nunique()),seconds=round(time.monotonic()-start,2),
                        parity_max_abs=par['API_probability_max_abs'],stages=stats)

def run(ctx,prior,store,mark):
    import torch
    from b_scores import draw
    from researcher_stage import savejson,sha
    from core41 import factory
    from operator_models import china_labels
    h=ctx.h;d=ctx.dev.reset_index(drop=True);base=base_roles(d);t,q=design(d,ctx.cn,base)
    r=d.loc[base.eq('reserved_weight_update')].copy()
    mon=r.household.map(lambda k:draw(k,'A7-weight-monitor-13')>=.8)
    ev=r[mon].copy();r=r[~mon].copy()
    require(not set(r.household)&set(ev.household) and not (set(r.household)|set(ev.household))&(set(q.household)|set(t.household)),'weight/support/test overlap')
    for z in (r,ev):z['stage']=z.person.map(h.labels(z.person.unique(),ctx.sources))
    frac=(25,50,75,100);slots={};hist=[];signatures={};keys={}
    for pct in frac:
        k='A7_weight_'+str(pct);m=store.base/(k+'.json');p=store.base/(k+'.ckpt')
        g=r[r.household.isin(choose(r,pct/100))]
        sig=dict(software=store.lock,scope=ctx.seal,pct=pct,gradient=h.frame_hash(g[KEY+['stage']]),monitor=h.frame_hash(ev[KEY+['stage']]))
        if m.exists():
            rec=json.loads(m.read_text('utf8'));require(rec['signature']==sig and (rec['hash'] is None or sha(p)==rec['hash']),'A7 weight changed')
        else:
            mark('A7_TWO_STAGE_WEIGHT_UPDATE',fraction=pct)
            if set(g.stage.unique())!={0,1,2} or set(ev.stage.unique())!={0,1,2}:
                rec=dict(signature=sig,hash=None,status='not estimable: a required development class absent')
            else:
                w,st=adapt(ctx,g,ev);tmp=p.with_suffix('.partial');torch.save(w,tmp);tmp.replace(p);del w;gc.collect();torch.cuda.empty_cache()
                rec=dict(signature=sig,hash=sha(p),status='completed',details=st)
            savejson(m,rec)
        if rec['hash'] is not None:slots[pct]=p
        signatures[pct]=rec
    eligible=[k for k in frac if k in slots]
    best=min(eligible,key=lambda k:(signatures[k]['details']['stages'][-1]['development_loss'],k)) if eligible else None
    store.commit('A7_development_selection',dict(selected_percent=best,weights={str(k):signatures[k]['hash'] for k in frac}))
    for k,rec in signatures.items():
        for st in rec.get('details',{}).get('stages',[{}]):
            hist.append(dict(percent=k,status=rec['status'],chosen_on_development=k==best,**{v:y for v,y in rec.get('details',{}).items() if v!='stages'},**st))
    y=t.person.map(h.labels(t.person.unique(),ctx.sources)).to_numpy(int);require(set(y)=={0,1,2},'ICL training pool lacks a class')
    spec0=dict(roster=h.frame_hash(q[KEY]),training=h.frame_hash(t[KEY]),scientific=ctx.seal)
    for pct in [0,*eligible]:
        for a in ARMS:
            code=f'A7_{pct}_{a}';wt=slots.get(pct);cfg=ctx.cfg['BDR' if a=='BDR' else 'BR'];spec=dict(**spec0,config=cfg,weight=(sha(wt) if wt else ctx.weight),arm=a)
            p=store.get(code,spec)
            if p is None:
                mark('A7_IN_CONTEXT_PREDICTION',fraction=pct,input=a);sc=reference(ctx,prior,d,base,q,a) if pct==0 else None
                if sc is None:
                    (xt,xq),cat=matrix(h,t,q,a,True);clf=factory(cfg,cat)
                    if wt:clf.set_params(model_path=wt)
                    clf.fit(xt,y);sc=h.predict(clf,xq,True)[:,2];del clf;gc.collect();torch.cuda.empty_cache()
                p=pd.DataFrame(dict(score=sc));store.put(code,p,spec)
            require(len(p)==len(q) and p.score.between(0,1).all(),'invalid A7 probabilities');keys[pct,a]=(code,spec)
    store.commit('A7_sealed_predictions',{code:sha(store.path(code)) for code,spec in keys.values()})
    mark('A7_SCORING_SEALED_PREDICTIONS')
    labs=pd.concat([h.labels(q.loc[q.evaluation.eq('overseas test'),'person'].unique(),ctx.sources),china_labels(h,ctx.cn)])
    require(labs.index.is_unique,'evaluation overlap')
    rows=[]
    for (pct,a),(code,spec) in keys.items():
        p=store.get(code,spec)
        rows.extend(dict(percent=pct,input=a,chosen_on_development=pct==best,**val) for val in measures(q,p.score,labs))
    return {'A7_actual_updates.csv':hist,'A7_AUROC.csv':rows}
