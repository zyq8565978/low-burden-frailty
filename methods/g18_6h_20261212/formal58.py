"""Continuation of the reviewed G18 pilot. No model selection, pilot or archive replay."""
import time

import numpy as np
import fastengine as e
import fastmath as m
import fasttables as t


def require_prior(d, rows):
    t.validate({t.P: rows}, d)
    expected = dict(decision='BUDGET_INFEASIBLE', reason_code='MINIMUM_OVER_BUDGET', target='B',
                    width=128, scope='NONE', per_source=0, pilot_calls=88, native_calls=88,
                    native_attempts=88, oom_calls=0, mask_states=0, native_reference_checked=True,
                    native_reference_mid_pass=False, batch_dependence_seen=False, repeat_instability_seen=False)
    e.need(all(d.get(k)==v for k,v in expected.items()), 'PREVIOUS_PILOT_NOT_ELIGIBLE')
    panels={(s,'PILOT',w) for s in t.FORMS for w in e.WIDTHS}
    panels.update(('ALL_FIVE','PILOT_ALL',w) for w in e.WIDTHS)
    e.need({(r['source'],r['phase'],int(r['width'])) for r in rows}==panels, 'PREVIOUS_PILOT_PANELS')


def run(ctx,store,scores,forms,until,mark,progress,prior_decision,pilot_rows):
    """until is an absolute monotonic deadline (net of earlier pilot and wrapper reserve).
    The calling operator authenticates the prior release. native_* and pilot_calls are
    NEW calls only. Reused archived pilot panels are explicitly marked PILOT/PILOT_ALL.
    """
    require_prior(prior_decision,pilot_rows)
    from local_models import torch
    start=time.monotonic(); native=None
    tables={t.P:[dict(r) for r in pilot_rows]}
    d=dict(target='B',scope='ALL58',per_source=32,width=128,decision='UNSUPPORTED',
           reason_code='TECHNICAL_FAILURE',pilot_calls=0,native_calls=0,native_attempts=0,
           native_rows=0,oom_calls=0,cache_hits=0,mask_states=0,comparison_rank_available=False)
    def stamp():
        d['elapsed_seconds']=time.monotonic()-start
        if native is not None:
            d.update(native_calls=native.n(),native_attempts=native.attempts,native_rows=native.rows,oom_calls=native.oom)
            if native.peak is not None:d['gpu_peak_mib']=native.peak
        progress(tables.copy(),d.copy())
    def done(decision,reason):
        d.update(decision=decision,reason_code=reason)
        t.validate(tables,d);stamp();return tables,d
    def clock():
        if time.monotonic()>=until:raise TimeoutError
    try:
        clock();mark('RESTORING_FROZEN_BDR')
        q,ix,x,bg,alg,names,hist,_=e.prep(ctx,store,scores,forms)
        e.need(forms==t.FORMS and x.shape[1]==len(names)==58 and set(ctx.h.R)==set(t.SEVEN),'FEATURE_SCOPE')
        people=q.person.to_numpy(); archive=scores.BDR_2.to_numpy(float)
        by={s:v[:32] for s,v in e.frozen_order(q,ix,forms).items()}
        cols=np.arange(58); seven=[names.index(c) for c in ctx.h.R]
        native=e.Calls(alg,until,torch); selected=np.concatenate(list(by.values()))
        endpoints={}; samples={}; ranking={}; formal={}
        mark('VERIFYING_FIXED_ENDPOINTS');stamp()
        for s,v in by.items():
            discrepancies=[]
            for ii in np.split(v,2):
                # Canonical f(x) = slot 0 with the two signed training anchors
                # repeated to width 128. This is not the archived full-batch f(x).
                ep=m.score_rows(native,x[ii],128,bg,'fixed'); endpoints.update(zip(ii,ep))
                mids=[m.probe_states(x[i],people[i],bg,cols) for i in ii]
                if any(len(z)==0 for z in mids):
                    return done('QC_FAILED','FORMAL_PARITY_FAILED')
                z=np.stack([p[0] for p in mids])
                fixed=m.score_rows(native,z,128,bg,'fixed')
                packed=m.score_rows(native,z,128,bg,'packed',reverse=True)
                discrepancies.extend(np.abs(fixed-packed))
                if np.max(discrepancies)>m.TOL:return done('PARITY_UNSTABLE','FORMAL_PARITY_FAILED')
                stamp()
            a=archive[v]; b=np.array([endpoints[i] for i in v])
            formal[s]=t.parity_row(s,'FORMAL',128,a,b,None,discrepancies,None,native.peak)
            tables[t.P].append(formal[s])
            d['max_archive_gap']=max(d.get('max_archive_gap',0.),float(np.max(np.abs(a-b))))
            if not e.archive_agreement(a,b,True):return done('PARITY_UNSTABLE','FORMAL_PARITY_FAILED')
        mark('EXPLAINING_FROZEN_ROSTER');stamp()
        for s,v in by.items():
            donor=np.zeros((2,7)); repeat=0.
            for ii in np.split(v,2):
                z=m.explain_block(native,x[ii],people[ii],bg,cols,np.array([endpoints[i] for i in ii]),
                                  width=128,scheme='packed',anchors=bg)
                st=z['stats']; samples.update(zip(ii,z['phi']))
                donor+=np.abs(z['donor_phi'][:,:,seven]).sum(axis=0)
                repeat=max(repeat,st['endpoint_repeat_max'],st['pool_terminal_max'])
                d['max_endpoint_error']=max(d.get('max_endpoint_error',0.),repeat)
                d['max_additivity_error']=max(d.get('max_additivity_error',0.),st['path_add_max'],st['additivity_max'])
                for k in ('mask_states','cache_hits'):d[k]+=int(st[k])
                stamp();mark('BLOCK_VERIFIED')
            formal[s]['maximum_repeat_error']=repeat
            ranking[s]=t.rank_row(s,len(v),donor[0]/len(v),donor[1]/len(v))
        clock();mark('VERIFYING_AGGREGATES')
        e.need(set(samples)==set(selected) and len(samples)==160,'FORMAL_ROSTER')
        main=t.summarize(scores,q,ix,selected,np.stack([samples[i] for i in selected]),names,list(ctx.h.R),
                         ctx.h.D,hist,forms,'B','ALL58',x)
        clock()
        tables.update(main)
        tables[t.BGR]=list(ranking.values())
        tables[t.R]=[t.rank_row(s,len(v),None,None) for s,v in by.items()]
        return done('COMPLETE','B_COMPLETE')
    except TimeoutError:
        return done('BUDGET_INFEASIBLE','WALLCLOCK')
    except m.ParityError as err:
        if 'add' in err.check:d['max_additivity_error']=err.maximum
        elif 'endpoint' in err.check or 'terminal' in err.check:d['max_endpoint_error']=err.maximum
        return done('QC_FAILED','FORMAL_PARITY_FAILED')
