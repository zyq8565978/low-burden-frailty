"""Frozen, researcher-only A4 explanation; importing this module never opens records."""
import hashlib
import importlib.util
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import fastmath as m
import fasttables as t

PREV = Path(__file__).resolve().parents[1] / 'g18_budget_20261211'
REVIEWED_BENCHMARK = '066c51855fd96b59465e16760af9ce117113d0222715cac714dda7bbce5d58d5'
WIDTHS = (1, 8, 32, 128)
SIZES = (128, 64, 32)
CHUNK = 16
TOL = 1.e-4


def need(ok, code):
    if not ok:
        raise ValueError(code)


def prep(ctx, store, scores, forms):
    p = PREV/'engine.py'
    sp = importlib.util.spec_from_file_location('g18_r3_prep_only',p)
    module = importlib.util.module_from_spec(sp);sp.loader.exec_module(module)
    return module.prep(ctx, store, scores, forms)


def geometry(x):
    # In the pinned earlier code every successful original width was repeated exactly
    # once. Its verified receipt stopped at ESTIMATING_BUDGET, before any other calls.
    # Original OOM retry only halves, and never increases width. With no regular
    # successful width other than 1536, 1379 is provably the single final partial.
    data = (PREV/'released/G18_DIAGNOSTICS_ONLY.zip').read_bytes()
    need(hashlib.sha256(data).hexdigest()==REVIEWED_BENCHMARK,'HISTORICAL_GEOMETRY')
    import io
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        old=json.loads(z.read('g18_diagnostics.json'))
    e=old['execution']; q=old['numerical']; w=old['timing']['native_by_width']
    need(e['reason']=='ESTIMATED_OVER_BUDGET' and e['stop_stage']=='ESTIMATING_BUDGET'
         and q['full_vs_archive']==dict(checked=len(x),failed=0,maximum=0.)
         and q['anchor_repeat']==dict(checked=2,failed=0,maximum=0.)
         and set(w)=={'1536','1379'} and w['1536']['successful_calls']==53
         and w['1379']['successful_calls']==2,'HISTORICAL_GEOMETRY')
    sentinel=x.dtype.type(-9.e25)
    need(not np.isinf(x).any() and not (x==sentinel).any(),'SENTINEL_COLLISION')
    u,inv=np.unique(np.where(np.isnan(x),sentinel,x),axis=0,return_inverse=True)
    u[u==sentinel]=np.nan; inv=inv.ravel()
    need(len(u)==52*1536+1379 and np.array_equal(u[inv],x,equal_nan=True),'HISTORICAL_GEOMETRY')
    def locate(i):
        j=int(inv[i]); first=(j//1536)*1536
        return u[first:first+1536],j-first
    return locate


def frozen_order(q,ix,forms):
    people=q.person.to_numpy(); db=q.db.to_numpy()
    def key(s,i):
        digest=hashlib.sha256(f'G18-20261211|{s}|{people[i]}'.encode()).digest()
        return int.from_bytes(digest[:8],'little')
    result={s:np.array(sorted(ix[db[ix]==s],key=lambda i:key(s,i)),dtype=int) for s in sorted(forms)}
    need(min(map(len,result.values()))>=32 and len(set(people[ix]))==len(ix),'ELIGIBLE_ROSTER')
    return result


def archive_agreement(a,b,check_rho):
    # Technical reporting prespecification for the DISTINCT function, not relaxed
    # SHAP tolerances. Does not inspect outcomes, precision, prevalence or rankings.
    d=np.abs(a-b)
    if d.max()>.02 or d.mean()>.005:
        return False
    if not check_rho: return True
    if max(np.ptp(a),np.ptp(b))==0: return bool(np.array_equal(a,b))
    return min(np.ptp(a),np.ptp(b))>0 and np.corrcoef(a,b)[0,1]>=.95


class Calls:
    def __init__(self,alg,until,torch):
        self.alg,self.until,self.torch=alg,until,torch
        self.times=defaultdict(list);self.rows=self.attempts=self.oom=0;self.peak=None
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    def __call__(self,x):
        if time.monotonic()>=self.until: raise TimeoutError()
        tg=self.torch;cuda=tg.cuda.is_available()
        if cuda:tg.cuda.synchronize()
        self.attempts+=1; start=time.perf_counter()
        try: r=self.alg.predict_proba(x)
        except tg.OutOfMemoryError:
            self.oom+=1
            if cuda: tg.cuda.empty_cache()
            raise
        if cuda:
            tg.cuda.synchronize();self.peak=float(tg.cuda.max_memory_allocated()/2**20)
        self.times[len(x)].append(time.perf_counter()-start);self.rows+=len(x)
        return r
    def n(self): return sum(map(len,self.times.values()))
    def rate(self,w):
        elapsed=self.times[w];return float(np.quantile(elapsed[1:] or elapsed,.90))


def run(ctx,store,scores,forms,until,mark,progress):
    from local_models import torch
    start=time.monotonic()
    result=dict(decision='UNSUPPORTED',target='NONE',scope='NONE',per_source=0,width=0,
                reason_code='PILOT_NOT_SUPPORTED',mask_states=0,cache_hits=0)
    tables={'benchmark_parity.csv':[]}
    native=None; pilot={}
    def stamp():
        result['elapsed_seconds']=float(time.monotonic()-start)
        if native:
            result.update(native_calls=native.n(),native_rows=native.rows,native_attempts=native.attempts,oom_calls=native.oom)
            if native.peak is not None:result['gpu_peak_mib']=native.peak
        progress(tables.copy(),result.copy())
    def done(decision,reason):
        result.update(decision=decision,reason_code=reason);stamp();return tables,result
    def budget():
        if time.monotonic()>=until:raise TimeoutError()
    try:
        budget();mark('RESTORING_FROZEN_BDR')
        q,ix,x,bg,alg,names,hist,_=prep(ctx,store,scores,forms)
        need(len(names)==x.shape[1]==58 and len(ctx.h.R)==7,'FEATURE_SCOPE')
        allcols=np.arange(len(names));seven=np.array([names.index(n) for n in ctx.h.R])
        by=frozen_order(q,ix,forms);people=q.person.to_numpy(); archive=scores.BDR_2.to_numpy(float)
        native=Calls(alg,until,torch); ids=np.concatenate([v[:2] for v in by.values()])
        labels=q.db.to_numpy()[ids]; mid=[m.probe_states(x[i],people[i],bg,allcols) for i in ids]
        if not all(len(v)==2 for v in mid):return done('UNSUPPORTED','PILOT_NOT_SUPPORTED')
        queries=np.concatenate([np.concatenate([x[[i]],z]) for i,z in zip(ids,mid)])
        mark('TESTING_FAST_BATCHES')
        instability=False;peer_seen=False;width_seen=False
        for w in WIDTHS:
            st=time.perf_counter()
            try:
                a=m.score_rows(native,queries,w,bg).reshape(-1,3)
                if w==1:
                    rep=m.score_rows(native,queries[::3],1,bg)
                    delta=np.abs(rep-a[:,0]);other=np.zeros_like(a)
                else:
                    # Same peers, length and location for all ten respondents.
                    rep=m.score_rows(native,queries,w,bg)
                    delta=np.abs(rep-a.ravel())
                    # Change peers (training pad and target ordering) AND positions;
                    # do not mislabel this joint perturbation as an isolated slot effect.
                    other=np.abs(m.score_rows(native,queries,w,bg[::-1],reverse=True).reshape(-1,3)-a)
            except torch.OutOfMemoryError:continue
            dur=time.perf_counter()-st; dr=float(delta.max())
            if len(pilot):width_seen |= bool(np.max(np.abs(a-next(iter(pilot.values()))['v']))>TOL)
            miderr=np.abs(other[:,1:])
            repeat_ok=dr<=TOL;instability|=not repeat_ok;peer_seen|=bool(other.max()>TOL and repeat_ok)
            vals=dict(v=a,archive=np.abs(a[:,0]-archive[ids]),rep=dr,mid=float(miderr.max()),
                      stable_layout=bool(other.max()<=TOL and repeat_ok),
                      match=bool(other.max()<=TOL and repeat_ok and np.max(np.abs(a[:,0]-archive[ids]))<=TOL))
            pilot[w]=vals
            for db in by:
                z=labels==db
                tables['benchmark_parity.csv'].append(t.parity_row(db,'PILOT',w,archive[ids][z],a[z,0],delta,None if w==1 else miderr[z],dur,native.peak))
            tables['benchmark_parity.csv'].append(t.parity_row('ALL_FIVE','PILOT_ALL',w,archive[ids],a[:,0],delta,None if w==1 else miderr,dur,native.peak))
            result.update(batch_dependence_seen=peer_seen,width_dependence_seen=width_seen,repeat_instability_seen=instability,
                          pilot_calls=native.n(),max_archive_gap=float(vals['archive'].max()))
            stamp()
        if not pilot: return done('UNSUPPORTED','PILOT_NOT_SUPPORTED')
        # Do the short-batch pilot first. Replay just five native endpoints and
        # five genuine intermediate states, not all native batches; the second
        # genuine midpoint was still included in all ten short-layout comparisons.
        raw_ref=np.empty((5,2));locate=geometry(x)
        for j,id_ in enumerate(ids[::2]):
            b,k=locate(id_); rows=queries[6*j:6*j+2]
            for h,state in enumerate(rows):
                xx=b.copy();xx[k]=state
                ans=np.asarray(native(xx),float)
                need(ans.shape==(len(xx),3) and np.isfinite(ans[k]).all() and (ans[k]>=0).all()
                     and (ans[k]<=1).all() and abs(ans[k].sum()-1.)<=1.e-5,'REFERENCE_PROBABILITY')
                raw_ref[j,h]=ans[k,2]
                if h==0 and abs(raw_ref[j,0]-archive[id_])>TOL:
                    return done('QC_FAILED','NATIVE_CONTEXT_NOT_VERIFIED')
        for z in pilot.values():
            z['match'] &= bool(np.abs(z['v'][::2,1]-raw_ref[:,1]).max()<=TOL)
        result.update(native_reference_checked=True,pilot_calls=native.n());stamp()
        matches=[w for w,z in pilot.items() if z['match']]
        if matches:
            target='A'; w=min(matches,key=lambda w:native.rate(w)/w); scheme='packed'
        else:
            # A small-width effect need not imply dependence on *peers* at that
            # same width. Consider just the one fastest stable candidate. For B
            # define f_w(x) by one target in slot zero and constant training anchors.
            # Packed calculations are tested approximations to that point function.
            target='B'; w=0;scheme='fixed'
            possible=[k for k in pilot if k>1 and pilot[k]['stable_layout']
                      and archive_agreement(archive[ids],pilot[k]['v'][:,0],False)]
            if possible:
                test=min(possible,key=lambda k:native.rate(k)/k)
                keep=np.asarray([j for j in range(len(queries)) if j%3!=2])
                canon=m.score_rows(native,queries[keep],test,bg,'fixed')
                if np.max(np.abs(canon-pilot[test]['v'].ravel()[keep]))<=TOL and archive_agreement(archive[ids],canon[::2],False):
                    w=test;scheme='packed'
                result['pilot_calls']=native.n()
            if not w:
                if 1 not in pilot or not pilot[1]['stable_layout']:
                    return done('PARITY_UNSTABLE','SHORT_FUNCTION_UNSTABLE')
                if not archive_agreement(archive[ids],pilot[1]['v'][:,0],False):
                    result['max_archive_gap']=float(pilot[1]['archive'].max())
                    return done('PARITY_UNSTABLE','LOW_ARCHIVE_AGREEMENT')
                w=1
        result.update(target=target,width=w,max_archive_gap=float(pilot[w]['archive'].max()),
                      native_reference_mid_pass=bool(np.abs(raw_ref[:,1]-pilot[w]['v'][::2,1]).max()<=TOL))
        mark('SELECTING_BUDGET')
        def chunks(n):
            for s,v in by.items():
                for k in range(0,n,CHUNK):yield s,v[k:min(k+CHUNK,n)]
        # Counts from the actual frozen masks, no classification labels; each true
        # model call is separately timed (not seconds per subject-questionnaire).
        def forecast(n,cols):
            n_calls=0
            for _,ii in chunks(n):
                budget()
                cost=m.work_rows(x[ii],people[ii],bg,cols,w,scheme)['native_calls']
                endpoints=len(ii) if scheme=='fixed' else (len(ii)+w-1)//w
                if target=='B' and scheme=='packed':
                    endpoints=2*len(ii)+(len(ii)+w-1)//w   # canonical endpoints, canonical+packed midpoints
                n_calls+=cost+endpoints
            return 1.25*n_calls*native.rate(w)
        status=None
        for scope,cols,field in [('ALL58',allcols,'projected_full58_hours'),('CURRENT7_FIXED_OTHERS',seven,'projected_current7_hours')]:
            minima=forecast(32,cols);result[field]=minima/3600; stamp()
            if minima>until-time.monotonic():continue
            for n in SIZES:
                if min(map(len,by.values()))<n:continue
                if (minima if n==32 else forecast(n,cols))<=until-time.monotonic():
                    status=(scope,cols,n);break
            if status:break
        if status is None:return done('BUDGET_INFEASIBLE','MINIMUM_OVER_BUDGET')
        scope,cols,n=status;result.update(scope=scope,per_source=n)
        mark('EXPLAINING_FROZEN_ROSTER')
        # The conditional game holds 51 columns fixed and has different intermediate
        # inputs. Gate them as such, rather than inheriting checks of the 58-column game.
        if scope=='CURRENT7_FIXED_OTHERS' and target=='A':
            cond=[m.probe_states(x[i],people[i],bg,cols) for i in ids]
            if any(len(z)<1 for z in cond):return done('UNSUPPORTED','PILOT_NOT_SUPPORTED')
            zz=np.stack([z[0] for z in cond]);small=m.score_rows(native,zz,w,bg,scheme)
            swapped=m.score_rows(native,zz,w,bg[::-1],scheme,reverse=True)
            if np.max(np.abs(small-swapped))>TOL:return done('PARITY_UNSTABLE','SHORT_FUNCTION_UNSTABLE')
            for j,i in enumerate(ids[::2]):
                b,k=locate(i); xx=b.copy();xx[k]=zz[2*j]
                if abs(native(xx)[k,2]-small[2*j])>TOL:
                    result['native_reference_mid_pass']=False
                    return done('PARITY_UNSTABLE','NATIVE_CONTEXT_NOT_VERIFIED')
        cache={};vectors={};statuspar={};donor_ranks={}
        idx=[list(cols).index(j) for j in seven]
        for s,ii in chunks(n):
            ep=m.score_rows(native,x[ii],w,bg,'fixed' if target=='B' else scheme)
            cache.update(zip(ii,ep))
            if target=='B' and scheme=='packed':
                candidates=[m.probe_states(x[i],people[i],bg,cols) for i in ii]
                block=[z[0] for z in candidates if len(z)]
                if block:
                    z=np.stack(block)
                    canonical=m.score_rows(native,z,w,bg,'fixed')
                    packed=m.score_rows(native,z,w,bg,'packed',reverse=True)
                    if np.max(abs(canonical-packed))>TOL:return done('PARITY_UNSTABLE','FORMAL_PARITY_FAILED')
        for s,v in by.items():
            ii=v[:n]; a=archive[ii];b=np.array([cache[i] for i in ii])
            tables['benchmark_parity.csv'].append(t.parity_row(s,'FORMAL',w,a,b,None,None,None,native.peak))
            result['max_archive_gap']=max(result['max_archive_gap'],float(np.max(abs(a-b))))
            statuspar[s]=(np.max(np.abs(a-b))<=TOL if target=='A' else archive_agreement(a,b,True))
        if not all(statuspar.values()):return done('PARITY_UNSTABLE','FORMAL_PARITY_FAILED')
        for s,ii in chunks(n):
            z=m.explain_block(native,x[ii],people[ii],bg,cols,np.array([cache[i] for i in ii]),
                              archived=archive[ii] if target=='A' else None,width=w,scheme=scheme,anchors=bg)
            vectors.update(zip(ii,z['phi']));stats=z['stats']
            if target=='B':
                donor_ranks.setdefault(s,np.zeros((2,7)))
                donor_ranks[s]+=np.abs(z['donor_phi'][:,:,idx]).sum(0)
            for k in ['mask_states','cache_hits']:result[k]+=int(stats[k])
            result['max_additivity_error']=max(result.get('max_additivity_error',0.),stats['additivity_max'],stats['path_add_max'])
            result['max_endpoint_error']=max(result.get('max_endpoint_error',0.),stats['endpoint_repeat_max'],stats['pool_terminal_max'])
            if target=='A':
                result['max_archive_gap']=max(result['max_archive_gap'],stats['endpoint_archive_max'])
            stamp()
        if target=='B':
            rank=[]
            tables['background_rank_stability.csv']=[t.rank_row(s,n,z[0]/n,z[1]/n) for s,z in donor_ranks.items()]
            alt=next((v for v in ([1] if w!=1 else [8,32,128]) if v in pilot and pilot[v]['rep']<=TOL),None)
            spare_end=until-60.
            if alt is not None:
                calls=sum(m.work_rows(x[v[:10]],people[v[:10]],bg,cols,alt,'fixed')['native_calls']+10 for v in by.values())
                if 1.25*calls*native.rate(alt)>=spare_end-time.monotonic():alt=None
            for s,v in by.items():
                ii=v[:10]; other=None;one=None
                if alt is not None:
                    native.until=spare_end
                    try:
                        ep=m.score_rows(native,x[ii],alt,bg,'fixed')
                        chk=m.explain_block(native,x[ii],people[ii],bg,cols,ep,width=alt,scheme='fixed',anchors=bg)
                        one=np.mean(np.abs(np.stack([vectors[i] for i in ii])[:,idx]),axis=0)
                        other=np.mean(np.abs(chk['phi'][:,idx]),axis=0)
                    except (m.ParityError,torch.OutOfMemoryError,TimeoutError): alt=None
                    finally: native.until=until
                rank.append(t.rank_row(s,len(ii),one,other))
            tables['ranking_stability.csv']=rank;result['comparison_rank_available']=any(r['result']=='estimated' for r in rank)
        selected=np.concatenate([v[:n] for v in by.values()])
        mark('VERIFYING_AGGREGATES')
        tables.update(t.summarize(scores,q,ix,selected,np.stack([vectors[i] for i in selected]),names,list(ctx.h.R),ctx.h.D,hist,forms,target,scope,x))
        return done('COMPLETE','AC_COMPLETE' if target=='A' else 'B_COMPLETE')
    except TimeoutError:
        return done('BUDGET_INFEASIBLE','WALLCLOCK')
    except m.ParityError as e:
        if 'add' in e.check:result['max_additivity_error']=e.maximum
        elif 'endpoint' in e.check or 'terminal' in e.check:result['max_endpoint_error']=e.maximum
        return done('QC_FAILED','FORMAL_PARITY_FAILED')
