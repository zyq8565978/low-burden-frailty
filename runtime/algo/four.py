"""Four missing overall summaries. Five strata panels, with ELSA replayed last."""
import hashlib
import json
import time
import numpy as np
import fastengine as engine
import fastmath as m
import fasttables as ft
import aggregate as agg
import strata

need = engine.need
SOURCES = tuple(s for s in sorted(agg.FORMS) if s != 'ELSA') + ('ELSA',)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(',', ':'),default=str).encode()).hexdigest()


def calculate(native, x, people, bg, archived, seven,frame):
    """A self-contained block. Retain sufficient moments to check the full cohort after resume."""
    cols = np.arange(58)
    start = native.n()
    endpoint = m.score_rows(native, x, 128, bg, 'fixed')
    mids = [m.probe_states(row, person, bg, cols) for row, person in zip(x, people)]
    need(all(len(states) for states in mids), 'missing probe state')
    z = np.stack([states[0] for states in mids])
    discrepancy = float(np.max(np.abs(m.score_rows(native,z,128,bg,'fixed') -
                                      m.score_rows(native,z,128,bg,'packed',reverse=True))))
    need(discrepancy <= m.TOL, 'fixed/packed probability mismatch')
    gap = np.abs(endpoint-archived)
    need(gap.max() <= .02, 'different archived function: maximum gap failed')
    result = m.explain_block(native,x,people,bg,cols,endpoint,width=128,scheme='packed',anchors=bg)
    st = result['stats']
    need(st['mask_states'] == 16*4*59 and native.n()-start == 33+st['native_calls'],
         'unexpected inference coverage')
    totals = agg.block(result['phi'],result['donor_phi'][:,:,[agg.NAMES.index(f) for f in seven]],seven)
    a, b = archived.astype(float), endpoint
    # These centered moments never identify individual query rows.
    moments = [a.mean(), b.mean(), np.sum((a-a.mean())**2), np.sum((b-b.mean())**2),
               np.dot(a-a.mean(), b-b.mean()), gap.mean(), gap.max()]
    return dict(totals=totals,groups=strata.block(result['phi'],frame,seven),
                moments=list(map(float,moments)), calls=native.n()-start,
                repeat=max(st['endpoint_repeat_max'],st['pool_terminal_max']),
                mid=max(discrepancy,st.get('mid_repeat_max',0.)),
                add=max(st['path_add_max'],st['additivity_max']))


def parity(s, pair):
    # Pool the 16+16 centered moments with the between-block term n1*n2/(n1+n2)=8.
    a,b = np.asarray([p['moments'] for p in pair],float)
    da,db = a[:2]-b[:2]
    va,vb,cov = a[2:5]+b[2:5]+8*np.array([da*da,db*db,da*db])
    mean = (a+b)/2
    gap = float(max(a[6],b[6]))
    corr = float(np.clip(cov/np.sqrt(va*vb),-1,1)) if min(va,vb)>0 else None
    need(gap <= .02 and mean[5] <= .005 and (gap==0 if corr is None else corr>=.95),
         'short-batch vs archive agreement')
    repeat = max(p['repeat'] for p in pair)
    mid = max(p['mid'] for p in pair)
    need(repeat<=m.TOL and mid<=m.TOL and max(p['add'] for p in pair)<m.ADD, 'parity thresholds')
    return dict(source=s,phase='FORMAL',width=128,people_band='10-99',result='estimated',
                sealed_mean=float(mean[0]),engine_mean=float(mean[1]),mean_signed_difference=float(mean[1]-mean[0]),
                mean_absolute_difference=float(mean[5]),maximum_absolute_difference=gap,pearson_r=corr,
                maximum_repeat_error=repeat,maximum_intermediate_context_error=mid,seconds=None,peak_mib=None)


def run(prepared, scores, seven, native, local, lock, write, read, status):
    q,ix,x,bg,_,names,_,scope=prepared
    need(tuple(names)==agg.NAMES and set(seven)==set(agg.SEVEN) and x.shape==(len(q),58),
         'frozen column order or scope')
    need(q[['person','family','household']].equals(scores[['person','family','household']])
         and q.iloc[ix].person.is_unique and len(set(ix))==len(ix), 'roster mismatch')
    eligible=engine.frozen_order(q,ix,agg.FORMS)
    people=q.person.to_numpy()
    archive=scores.BDR_2.to_numpy(float)
    binding=digest([lock,scope,list(seven),{s:v[:32].tolist() for s,v in eligible.items()}])
    rows, diagnostics, ranks, logs, layers=[],[],[],[],[]
    for source in SOURCES:
        selected=eligible[source][:32]
        pair=[]
        for i,idx in enumerate(np.split(selected,2),1):
            key=f'{source}_{i}'
            file=local/(key+'.json')
            if file.is_file():
                chk=read(file)
                data=chk['aggregate']
                need(chk['check']==digest([binding,key,data]), 'checkpoint or input changed')
            else:
                status('EXPLAINING_'+key,len(logs))
                start=time.monotonic()
                data=calculate(native,x[idx],people[idx],bg,archive[idx],seven,scores.iloc[idx])
                data['elapsed']=time.monotonic()-start
                write(file,dict(aggregate=data,check=digest([binding,key,data])))
                need(read(file)['aggregate']==data,'checkpoint readback')
            pair.append(data)
            logs.append(dict(source=source,block=i,**{k:data[k] for k in ('calls','elapsed','repeat','mid','add')}))
            status('SAVED_'+key,len(logs))
        diagnostics.append(parity(source,pair))
        layers.extend(strata.summarize(source,[d['groups'] for d in pair],scores.iloc[selected]))
        if source=='ELSA':
            donors=np.asarray([d['totals']['donor_abs'] for d in pair]).sum(axis=0)/32
            ranks.append(ft.rank_row(source,32,*donors))
            continue
        summary,donor1,donor2=agg.source_rows(source,[d['totals'] for d in pair],names,
                                q.iloc[eligible[source]],q.iloc[selected],x[selected],seven)
        ranks.append(ft.rank_row(source,32,donor1,donor2))
        rows.extend(summary)
    strata.validate(layers)
    return rows,diagnostics,ranks,logs,layers
