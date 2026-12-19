"""Frozen T1 adapter for the licensed, researcher-operated local console. No I/O on import."""
import gc
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

KEY = ['person', 'family', 'household']


def need(ok, message):
    if not ok:
        raise ValueError(message)


def _local():
    if os.name != 'nt' or not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise PermissionError('Use the authorised offline researcher console.')


def _rows(h, v2, expected, source):
    from resume_checks import exact_keys, roster
    from run_evidence import read, sha
    p = v2/'private'/(source+'_original_forms.dpapi')
    m = read(p.with_name(source+'_features.json'))
    need(m['inputs']['lock'] == expected and sha(p) == m['hashes'][0], 'Feature lineage mismatch')
    z = exact_keys(h.get_private(p)).reset_index(drop=True)
    base = exact_keys(h.records(source))
    base = base.loc[h.valid_scope(base)].reset_index(drop=True)
    keys = KEY if source == 'CHARLS' else KEY + ['role']
    need(z[keys].equals(base[keys]) and not {'fi','stage'}.intersection(z)
         and z.age.ge(50).all() and h.valid_scope(z).all() and z.db.eq(source).all(),
         'Frozen multimorbidity roster or outcome firewall mismatch')
    roster(z)
    return z


def load_development():
    """Only four sources of questionnaire rows; do not load Chinese records, predictions or labels."""
    _local()
    from researcher_stage import initialise
    h = initialise()
    import local_t1 as old
    from analysis21 import official_country, Study
    from local_models import WEIGHTS
    from rules21 import SOURCES
    from run_evidence import read, sha, SITE, V41
    up = read(old.V22/'prior_receipts.json')
    q = read(old.JOB/'lock_alignment_r1.json')
    seal = sha(old.JOB/'lock_alignment_r1.json')
    need(read(old.JOB/'all_predictions_sealed.json')['lock'] == seal and
         q['upstream_seal'] == up['V21_seal'], 'Historical model seal changed')
    cfg, units = q['configs']['BDR'], q['units']
    sel = read(V41/'source_selection.json')
    need(cfg == sel['configs'][sel['BDR']] and cfg['n_estimators'] == 32 and
         cfg['context_rows'] == 3000 and cfg['average_before_softmax'] and
         cfg['softmax_temperature'] == .8 and sha(WEIGHTS['class']) == q['weight'],
         'Frozen BDR model, context or weights changed')
    need(len(units) == len(set(units)) == 18 and set(SOURCES)-{'SHARE'} == {v for v in units if not v.startswith('SHARE-')}, 'Country set changed')
    v2 = SITE/old.V2.name
    fl = sha(v2/'lock.json')
    need(up['V2_decision']['lock'] == fl and read(v2/'selection_before_external.json')['winner'] == 'T1', 'Unexpected history model')
    dev = pd.concat([_rows(h, v2, fl, src) for src in SOURCES], ignore_index=True)
    dev['nation'] = official_country(dev)[0]
    tr, ca = Study.roles(dev.loc[dev.nation.isin(units)].reset_index(drop=True))
    need(set(tr.db) == set(ca.db) == set(SOURCES) and set(tr.nation) == set(units) and
         set(tr.person).isdisjoint(ca.person) and set(tr.household).isdisjoint(ca.household),
         'Unexpected training/calibration role or country coverage')
    return SimpleNamespace(h=h,tr=tr,ca=ca,cfg=cfg,seal=seal,weight=q['weight'],sources=tuple(SOURCES),
                           units=units,v2=v2,feature_lock=fl)


def labels(ctx, people):
    """Tokens of only the specified training people are decrypted. No calibration/test labels."""
    _local()
    ids = pd.Index(list(people)).unique()
    need(len(ids) and ids.isin(ctx.tr.person).all(), 'Outside the training label inventory')
    return ctx.h.labels(ids.to_numpy(), ctx.sources)


def calibration_labels(ctx):
    _local()
    need(ctx.ca.role.eq('calibrate').all(), 'Wrong calibration role')
    return ctx.h.labels(ctx.ca.person.unique(), ctx.sources)


def fit_predict(ctx, train_rows, labels_by_person, target_rows, *, pilot=False):
    """Raw frailty probabilities. Separate downstream calibration is not needed for the primary estimand."""
    _local()
    from analysis_v2 import mat
    from core41 import factory
    from local_models import torch
    from predict import unique_predict
    from resume_checks import roster, match_prediction
    many = isinstance(target_rows, (list,tuple))
    targets = list(target_rows) if many else [target_rows]
    tr = train_rows.reset_index(drop=True)
    r = roster(tr)
    need(tr.role.eq('train').all() and tr.person.isin(ctx.tr.person).all(), 'Wrong training role')
    expected = roster(ctx.tr.loc[ctx.tr.person.isin(tr.person)])
    need(r.equals(expected), 'All source forms of each selected person are required')
    ys = tr.person.map(labels_by_person)
    need(ys.isin([0,1,2]).all(), 'Missing or invalid budgeted development labels')
    classes = np.unique(ys.to_numpy(int))
    need(pilot or list(classes) == [0,1,2], 'Final sample lacks an original training class')
    for t in targets:
        roster(t)
        need(set(tr.person).isdisjoint(t.person) and set(tr.household).isdisjoint(t.household), 'Training and evaluation overlap')
    xs,cats,_ = mat(ctx.h,tr,targets,'BDR','T1')
    model = None
    try:
        if len(classes) > 1:
            model = factory(ctx.cfg,cats)
            model.fit(xs[0],ys.to_numpy(int))
            need(np.array_equal(model.classes_,classes) and model.get_params(deep=False)['random_state']==13 and
                 len(model.executor_.ensemble_configs)==ctx.cfg['n_estimators'], 'Frozen model class, seed or ensemble mismatch')
        out=[]
        for t, x in zip(targets,xs[1:],strict=True):
            if 2 not in classes or len(classes)==1:
                # Only allowed in the pilot; a single-class AUROC scorer is constant.
                p=np.full(len(t),float(2 in classes))
            else:
                raw=unique_predict(model,'class',x,True)
                need(raw.shape==(len(t),len(classes)) and np.isfinite(raw).all() and
                     np.allclose(raw.sum(1),1,atol=1e-5),'Invalid model probabilities')
                p=raw[:,np.flatnonzero(classes==2)[0]]
            f=t[KEY].copy().assign(raw_p2=p,person_p2=np.nan)
            match_prediction(roster(t),f)
            out.append(f)
        return out if many else out[0]
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def development_utility(validation_rows, pred, ys):
    """Mean of per-source means of scorable questionnaire AUROCs; same support across all arms."""
    from sklearn.metrics import roc_auc_score
    from resume_checks import roster, match_prediction
    match_prediction(roster(validation_rows),pred)
    z=validation_rows[KEY+['db']].merge(pred[KEY+['raw_p2']],on=KEY,validate='one_to_one')
    z['stage']=z.person.map(ys)
    need(z.stage.isin([0,1,2]).all() and set(z.db)=={'ELSA','HRS','MHAS','SHARE'}, 'Development validation requires all four sources')
    srcs=[]
    for _,s in z.groupby('db',sort=True):
        scores=[]
        for _,g in s.groupby('family',sort=True):
            y=g.stage.eq(2)
            if min(y.sum(),(~y).sum()) >= 10:
                scores.append(roc_auc_score(y,g.raw_p2))
        need(scores, 'No supported validation questionnaire in a development source')
        srcs.append(np.mean(scores))
    return float(np.mean(srcs))


def load_external(ctx, *, frozen):
    """After the control program seals its development choice, read target features & full comparator."""
    _local()
    need(isinstance(frozen,str) and re.fullmatch('[0-9a-f]{64}',frozen),'Missing development-choice receipt')
    import local_t1 as old
    from external22 import prior_plans
    from run_evidence import read, sha, SITE
    from resume_checks import roster, exact_keys, match_prediction
    up=read(old.V22/'prior_receipts.json')
    plans,elig=prior_plans(old.TOP,up)
    need(set(ctx.units)==set(elig)|({'HRS','ELSA','MHAS'}),'Country scope differs from original')
    m=plans['A_country_matched','BDR','T1',0]['pooled']
    bank=read(old.JOB/'all_predictions_sealed.json')
    p=Path(m['path'])
    need(p.resolve().is_relative_to(SITE.resolve()) and sha(p)==m['digest']==bank['models']['BDR|TabPFN']
         ==bank['arms']['BDR']['pooled'] and bank['lock']==ctx.seal,'Unrecognised frozen full-budget comparator')
    cn=_rows(ctx.h,ctx.v2,ctx.feature_lock,'CHARLS')
    for s in (ctx.tr,ctx.ca):
        need(set(cn.person).isdisjoint(s.person) and set(cn.household).isdisjoint(s.household),'External participant or household overlap')
    comparator=exact_keys(ctx.h.get_private(p))
    match_prediction(roster(cn),comparator)
    return cn,comparator


def external_scores(ctx, china_rows, prediction_dict, *, prediction_seal):
    """Single paired target evaluation with original target matching and bootstrap."""
    _local()
    need(isinstance(prediction_seal,str) and re.fullmatch('[0-9a-f]{64}',prediction_seal) and
         'full' in prediction_dict,'Missing prediction-bank seal or full comparator')
    from concurrent.futures import ThreadPoolExecutor
    from operator_models import china_labels
    from results21 import Target
    from resume_checks import roster, exact_keys, match_prediction
    from gain_eval import EQ
    cn=exact_keys(china_rows)
    expected=roster(cn)
    checked={k:exact_keys(p) for k,p in prediction_dict.items()}
    for p in checked.values():
        match_prediction(expected,p)
    y=china_labels(ctx.h,cn)
    with ThreadPoolExecutor(4) as pool:
        t=Target(cn,y,pool=pool,verify_first=True)
        values={k:t.read_scores(p)[EQ] for k,p in checked.items()}
    need(all(len(x)==1001 and np.isfinite(x).all() for x in values.values()) and
         round(float(values['full'][0]),3)==.817,'Unmatched full/external outcome or incomplete household draws')
    return values
