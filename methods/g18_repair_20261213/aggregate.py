"""G18 correction: population summaries only; no outcome or subgroup inputs."""
import math

FORMS = dict(HRS='conscientiousness', ELSA='swls', MHAS='swls',
             SHARE='casp_realisation', CHARLS='cesd_somatic_after_FI')
SEVEN = ('asinmiss', 'extreme', 'logresvar', 'mdistance', 'gnorm', 'lz', 'u3')
BACKGROUND = ('age', 'sex', 'education', 'language')
DISEASE = ('hypertension', 'diabetes', 'cancer', 'lung', 'heart', 'stroke', 'arthritis')
HISTORY = {'hx_available', 'hx_gap_months'}
for form, features in {
    'casp_pleasure': SEVEN, 'casp_realisation': SEVEN, 'friends_support': SEVEN, 'swls': SEVEN,
    'ces_enjoy': ('asinmiss', 'gnorm', 'u3'), 'ces_going': ('asinmiss', 'gnorm', 'u3'),
    'shared': ('asinmiss', 'gnorm', 'mdistance', 'u3'),
}.items():
    HISTORY.update('hx_' + form + '_' + name for name in features)
NAMES = BACKGROUND + DISEASE + SEVEN + tuple(sorted(HISTORY))
FIELDS = ('source', 'questionnaire', 'mode', 'stratum', 'level', 'people_band', 'feature',
          'feature_group', 'mean_absolute_SHAP_pp', 'mean_signed_SHAP_pp', 'share_all',
          'share_current_seven', 'observation_status', 'observed_band', 'input_available_band',
          'target', 'feature_scope')
FULL_FIELDS = FIELDS + ('rank_all',)
SEVEN_FIELDS = FULL_FIELDS + ('rank_seven',)


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _group(name):
    if name in SEVEN:
        return 'current_LQR'
    if name in DISEASE:
        return 'disease'
    return 'history' if name in HISTORY else 'background'


def _band(n):
    return '0' if n == 0 else '1-9' if n < 10 else '10-99'


def block(phi, donor_phi, seven):
    """Return only sufficient sums for one verified 16-person block, never row data."""
    import numpy as np
    v = np.asarray(phi, dtype=np.float64)
    donors = np.asarray(donor_phi, dtype=np.float64)
    _need(v.shape == (16, 58) and donors.shape == (16, 2, 7)
          and len(seven) == 7 and set(seven) == set(SEVEN), 'G18 block geometry')
    _need(np.isfinite(v).all() and np.isfinite(donors).all()
          and np.max(np.abs(v)) <= 1 and np.max(np.abs(donors)) <= 1, 'G18 non-probability unit')
    _need(np.max(np.abs(donors.mean(axis=1) - v[:, [NAMES.index(f) for f in seven]])) < 1e-8,
          'G18 donor mismatch')
    return dict(sum_abs=np.abs(v).sum(axis=0).tolist(), sum_signed=v.sum(axis=0).tolist(),
                donor_abs=np.abs(donors).sum(axis=0).tolist())


def source_rows(source, blocks, names, q_eligible, q_selected, x_selected, seven):
    """Combine two disjoint blocks. The caller binds the blocks to the frozen sample."""
    import numpy as np
    import pandas as pd
    _need(source in FORMS and source != 'ELSA' and tuple(names) == NAMES
          and len(seven) == 7 and set(seven) == set(SEVEN), 'G18 model columns or source')
    _need(len(blocks) == 2 and all(set(b) == {'sum_abs', 'sum_signed', 'donor_abs'} for b in blocks),
          'G18 checkpoint schema')
    _need(len(q_selected) == 32 and len(q_eligible) >= 32 and np.shape(x_selected) == (32, 58),
          'G18 invalid roster geometry')
    for frame in (q_eligible, q_selected):
        _need(frame.db.notna().all() and frame.db.eq(source).all()
              and frame.person.notna().all() and frame.person.is_unique, 'G18 wrong or duplicate participants')
    _need(q_selected.person.isin(q_eligible.person).all(), 'G18 out-of-scope participants')
    a, signed, donors = (np.asarray([b[k] for b in blocks], dtype=np.float64)
                         for k in ('sum_abs', 'sum_signed', 'donor_abs'))
    _need(a.shape == signed.shape == (2, 58) and donors.shape == (2, 2, 7)
          and np.all((np.abs(signed) <= a + 1e-12) & (a >= 0) & (a <= 16))
          and np.all((donors >= 0) & (donors <= 16)), 'G18 invalid block sums')
    idx = [names.index(name) for name in seven]
    _need(np.all(a[:, idx] <= donors.mean(axis=1) + 16e-8), 'G18 inconsistent donor sums')
    a, signed, donors = (v.sum(axis=0) / 32 for v in (a, signed, donors))
    total, current = float(a.sum()), float(a[idx].sum())
    _need(total > 0 and current > 0, 'G18 undefined feature shares')
    availability = pd.notna(np.asarray(x_selected)).sum(axis=0)
    rows = []
    for j, name in enumerate(names):
        obs, band = 'original_observation_unknown', ''
        if name in q_eligible:
            n = int(q_selected[name].notna().sum())
            band = _band(n)
            obs = ('observed_input' if n else 'not_observed_in_explained_stratum'
                   if q_eligible[name].notna().any() else 'not_observed_on_full_form')
        rows.append(dict(source=source, questionnaire=FORMS[source], mode='sample32', stratum='all',
                         level='all', people_band='10-99', feature=name, feature_group=_group(name),
                         mean_absolute_SHAP_pp=round(100 * float(a[j]), 4),
                         mean_signed_SHAP_pp=round(100 * float(signed[j]), 4),
                         share_all=round(float(a[j]) / total, 4),
                         share_current_seven=round(float(a[j]) / current, 4) if name in SEVEN else '',
                         observation_status=obs, observed_band=band, input_available_band=_band(availability[j]),
                         target='B', feature_scope='ALL58'))
    return rows, donors[0], donors[1]


def _numeric(value):
    # Canonicalise input from both CSV and memory; no free text passed to exports.
    v = float(value)
    _need(math.isfinite(v) and v == round(v, 4), 'G18 invalid disclosed precision')
    return v


def _rank(rows, field, rank):
    abs_pp = [r['mean_absolute_SHAP_pp'] for r in rows]
    total = sum(abs_pp)
    _need(total > 0 and abs(sum(r[field] for r in rows) - 1) <= 0.00005 * len(rows) + 1e-12,
          'G18 undefined or inconsistent shares')
    for r, a in zip(rows, abs_pp):
        share = r[field]
        # Each percentage-point value and share was independently rounded to four decimals.
        _need(0 <= share <= 1 and abs(share * total - a) <=
              0.00005 * (total + share * len(rows) + 1) + 1e-10, 'G18 share mismatch')
        r[rank] = 1 + sum(other > a for other in abs_pp)


def combine(new_rows, elsa_rows):
    """Merge one approved source with four recomputed sources; rank on disclosed mean |SHAP|."""
    _need(len(new_rows) == 232 and len(elsa_rows) == 58, 'G18 incomplete rows')
    groups = {s: {} for s in FORMS}
    for batch, prior in ((new_rows, False), (elsa_rows, True)):
        for item in batch:
            _need(set(item) == set(FIELDS), 'G18 unexpected output field')
            r = {k: item[k] for k in FIELDS}
            s, f = r['source'], r['feature']
            _need(s in FORMS and (s == 'ELSA') == prior and f in NAMES and f not in groups[s]
                  and r['questionnaire'] == FORMS[s] and r['feature_group'] == _group(f)
                  and (r['mode'], r['stratum'], r['level'], r['people_band'], r['target'], r['feature_scope'])
                  == ('sample32', 'all', 'all', '10-99', 'B', 'ALL58'), 'G18 scope or duplicate')
            valid = {'original_observation_unknown': ('',), 'not_observed_on_full_form': ('0',),
                     'not_observed_in_explained_stratum': ('0',), 'observed_input': ('1-9', '10-99')}
            _need(r['observed_band'] in valid.get(r['observation_status'], ())
                  and r['input_available_band'] in ('0', '1-9', '10-99'), 'G18 invalid coverage bands')
            for field in ('mean_absolute_SHAP_pp', 'mean_signed_SHAP_pp', 'share_all'):
                r[field] = _numeric(r[field])
            _need(abs(r['mean_signed_SHAP_pp']) <= r['mean_absolute_SHAP_pp'] <= 100, 'G18 invalid units')
            if f in SEVEN:
                r['share_current_seven'] = _numeric(r['share_current_seven'])
            else:
                _need(r['share_current_seven'] in ('', None), 'G18 extraneous share')
                r['share_current_seven'] = ''
            groups[s][f] = r
    full, seven = [], []
    for group in groups.values():
        _need(len(group) == 58, 'G18 incomplete cohort')
        rows = [group[f] for f in NAMES]
        _rank(rows, 'share_all', 'rank_all')
        current = [group[f].copy() for f in SEVEN]
        _rank(current, 'share_current_seven', 'rank_seven')
        full.extend(rows)
        seven.extend(current)
    return full, seven
