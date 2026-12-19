"""New, retrospective acquisition experiment. The caller supplies the locally authorised adapter."""
from itertools import combinations
import hashlib
import json
import math

import numpy as np
import pandas as pd

import design

TARGET = 0.813
DEV_TOLERANCE = 0.004
ARMS = ('guided', 'random')
KEY = ['person', 'family', 'household']


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def subset(rows, people):
    ids = pd.Index(people.person)
    need(ids.is_unique, 'Person IDs must be source-qualified and unique')
    out = rows[rows.person.isin(ids)].reset_index(drop=True)
    need(len(ids) == out.person.nunique(), 'Missing selected participants')
    return out


def nominate(dev, margin=DEV_TOLERANCE):
    # First point in an uninterrupted tail of budgets within margin of full in development.
    need(set(dev) == set(design.GRID) and all(math.isfinite(x) for x in dev.values()), 'Incomplete development curve')
    return min(b for b in design.GRID if all(dev[k] >= dev[100]-margin-1e-12 for k in design.GRID if k >= b))


def savings_table(curve, dev_choice):
    need(set(curve) == set(design.GRID) and all(math.isfinite(x) for x in curve.values()), 'Incomplete external curve')
    # Compare UNROUNDED points. A crossing is not evidence of statistical noninferiority.
    crosses = [b for b in design.GRID if curve[b] >= TARGET]
    def row(why, b):
        return {'selection': why, 'training_budget_pct': b, 'nominal_saved_pct': 100-b if b is not None else None,
                'target_AUROC': TARGET, 'observed_AUROC': round(float(curve[b]), 3) if b is not None else None,
                'met_target_unrounded': bool(curve[b] >= TARGET) if b is not None else False}
    return [row('development-nominated, evaluated in CHARLS', dev_choice),
            row('prespecified 60 percent, evaluated in CHARLS', 60),
            row('descriptive: lowest tested budget meeting target in CHARLS', min(crosses) if crosses else None)]


def run(api, store, mark, summarise, band, ctx=None):
    if ctx is None: ctx = api.load_development()
    tr = ctx.tr
    p = design.prepare_people(tr[['db','person','household']].drop_duplicates().rename(columns={'db':'source'}))
    pilot_t, pilot_v = design.pilot_split(p)
    tv = subset(tr, pilot_v)
    need(set(pilot_t.household).isdisjoint(pilot_v.household), 'Shared valuation household')
    need(set(tr.household).isdisjoint(ctx.ca.household), 'Shared calibration household')
    pilot_labels = api.labels(ctx, list(pilot_t.person)+list(pilot_v.person))
    u = {frozenset(): .5}
    for i in range(1, 5):
        for sources in combinations(design.SOURCES, i):
            part = subset(tr, pilot_t[pilot_t.source.isin(sources)])
            key = 'dev_coal_'+'_'.join(sources)
            mark('PILOT_SOURCE_VALUATION', key)
            pred = store.frame(key, lambda: api.fit_predict(ctx,part,pilot_labels.loc[part.person.unique()],tv,pilot=True))
            u[frozenset(sources)] = float(api.development_utility(tv,pred,pilot_labels))
    phi = design.shapley(u)
    plans = design.acquisition(p, phi)
    need(set(plans)=={(a,b) for a in ARMS for b in design.GRID}, 'Incomplete acquisition plan')
    frozen = store.seal('policies', {'scope':ctx.seal, 'development_shapley':phi,
        'members':{f'{a}_{b}':digest(g.person.astype(str).tolist()) for (a,b),g in sorted(plans.items())}})
    cn, full = api.load_external(ctx, frozen=frozen)  # frozen inputs and scores only, not labels
    cal_y = api.calibration_labels(ctx)
    dev = {}; pred_cn = {}; counts = {}
    for b in design.GRID:
        for a in (ARMS if b < 100 else ('guided',)):
            key = f'{a}_{b}'
            g = plans[a,b]; t = subset(tr,g)
            counts[a,b] = len(g)
            need(len(g) == len(p)*b//100, 'Training label budget mismatch')
            mark('FROZEN_POLICY_PREDICTIONS', key)
            def fit_packet():
                y = api.labels(ctx, g.person.tolist())
                # Separate predictions per dataset: never refit or transform on the target.
                if b == 100:
                    cal = api.fit_predict(ctx,t,y,ctx.ca)
                    return cal.assign(_area='development')
                cal, china = api.fit_predict(ctx,t,y,[ctx.ca,cn])
                return pd.concat([cal.assign(_area='development'),china.assign(_area='China')],ignore_index=True)
            frame = store.frame(key,fit_packet)
            cp = frame.loc[frame._area.eq('development')].drop(columns='_area')
            dev[a,b] = float(api.development_utility(ctx.ca,cp,cal_y))
            pred_cn[key] = full if b==100 else frame.loc[frame._area.eq('China')].drop(columns='_area')
    pred_cn['random_100'] = pred_cn['guided_100']
    dev['random',100] = dev['guided',100]; counts['random',100] = counts['guided',100]
    choices = {a:nominate({b:dev[a,b] for b in design.GRID}) for a in ARMS}
    seal = store.seal('before_china_outcomes', {'policies':frozen,'dev_choice':choices,
            'dev_AUC':{f'{a}_{b}':v for (a,b),v in dev.items()},
            'predictions':{k:hashlib.sha256(pd.util.hash_pandas_object(v[KEY+['raw_p2']], index=False).values.tobytes()).hexdigest()
                           for k,v in pred_cn.items()}})
    mark('SCORING_SEALED_PREDICTIONS', 'paired China household bootstrap')
    bank = dict(pred_cn, full=full)
    v = api.external_scores(ctx,cn,bank,prediction_seal=seal)
    need(set(v)==set(bank) and all(len(x)==1001 for x in v.values()), 'Incomplete paired evaluation')
    need(np.isfinite(v['full'][0]) and round(float(v['full'][0]),3)==0.817, 'Frozen full benchmark not reproduced')
    curve=[]; diffs=[]; xs=[]
    for a in ARMS:
        vals={}
        for b in design.GRID:
            s=v[f'{a}_{b}']; vals[b]=float(s[0])
            curve.append(dict(policy=a,budget_pct=b,nominal_saved_pct=100-b,
                 train_people_band=band(counts[a,b]),development_AUROC=round(dev[a,b],3),
                 reached_0813_unrounded=bool(vals[b]>=TARGET), **summarise(s)))
            diffs.append(dict(budget_pct=b,contrast=f'full minus {a}',**summarise(v['full']-s)))
            if a=='guided':
                diffs.append(dict(budget_pct=b,contrast='guided minus random',**summarise(s-v[f'random_{b}'])))
        xs.extend(dict(policy=a,**r) for r in savings_table(vals,choices[a]))
    return {'china_curve.csv':curve, 'paired_differences.csv':diffs,'target_0813.csv':xs,
            'development_source_value.csv':[dict(source=s,shapley_dev_AUROC=round(float(phi[s]),3)) for s in design.SOURCES]}
