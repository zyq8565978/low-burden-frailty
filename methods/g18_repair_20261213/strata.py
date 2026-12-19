"""G19: reviewable margins only. Block summaries are private and never released."""
from itertools import combinations
import math

from aggregate import FORMS, NAMES, SEVEN

LEVELS = {'age': ('50-64', '65-74', '75-84', '85+'),
          'sex_code': ('1.0', '2.0'), 'education_code': ('1.0', '2.0', '3.0'),
          'literacy_verified': ('0.0', '1.0')}
SHARES = tuple('share_' + f for f in SEVEN)
FIELDS = ('source', 'questionnaire', 'stratum', 'level', 'people_band',
          'shap_status', 'auc_status', 'sample_AUC_BDR_2') + SHARES
NOTE = (
    'G19 在每库固定32人的解释样本中，沿用50–64、65–74、75–84及≥85岁、原性别和教育编码；'
    '仅在 MHAS、CHARLS 独立核实识字变量时分层，教育不替代识字。缺失值不单列。'
    '七项占比为各层当前回应指标的平均绝对 SHAP 值除以七项之和，基于 A4 固定128行短批，'
    '不是58项总贡献占比；未观测指标的贡献不表示实际作答。单层不足10人及可由已列边际与总体'
    '反推出小组的互补层不公布；空白不代表零贡献。'
    'sample_AUC_BDR_2 在可披露层同时至少有10名衰弱和10名非衰弱者时，'
    '用解释样本的原封存 BDR_2 概率比较衰弱与其他两类；不是短批评分 AUC，也非全样本分层 AUC。')


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)


def _masks(frame):
    import numpy as np
    import pandas as pd
    age = pd.cut(frame.age, [49, 64, 74, 84, np.inf], labels=LEVELS['age'])
    for level in LEVELS['age']:
        yield 'age', level, age.eq(level).to_numpy(dtype=bool)
    for name, col in [('sex_code', 'sex'), ('education_code', 'education'),
                      ('literacy_verified', 'literacy_verified')]:
        if col not in frame and col == 'literacy_verified':
            continue
        data = frame[col]
        for level in LEVELS[name]:
            yield name, level, data.eq(float(level)).fillna(False).to_numpy(dtype=bool)


def block(phi, scores_sample, seven):
    import numpy as np
    x = np.asarray(phi, dtype=float)
    _need(len(scores_sample) == 16 and x.shape == (16, 58)
          and len(seven) == 7 and set(seven) == set(SEVEN) and np.isfinite(x).all(),
          'G19 block geometry')
    values = np.abs(x[:, [NAMES.index(name) for name in SEVEN]])
    _need(np.max(values) <= 1, 'G19 invalid probability units')
    return {axis + ':' + level: [int(mask.sum()), values[mask].sum(axis=0).tolist()]
            for axis, level, mask in _masks(scores_sample)}


def _safe_to_add(basis, mask):
    """Protect any new <10-person linear contrast, including across different axes.

    On rows where such a contrast vanishes, the new mask must be a linear
    combination of the old columns. Enumerate the possible independent rows of
    that system, grouping identical patterns first. Existing basis is safe.
    """
    import numpy as np
    mat = np.column_stack(basis + [mask]).astype(float)
    if np.linalg.matrix_rank(mat) == len(basis):
        return True
    patterns, weights = np.unique(mat, axis=0, return_counts=True)
    for indices in combinations(range(len(patterns)), len(basis)):
        selected = patterns[list(indices)]
        try:
            coeff = np.linalg.solve(selected[:, :-1], selected[:, -1])
        except np.linalg.LinAlgError:
            continue
        residual = np.abs(patterns[:, :-1] @ coeff - patterns[:, -1])
        if weights[residual > 1e-8].sum() < 10:
            return False
    basis.append(mask)
    return True


def _keys(source):
    for axis, levels in LEVELS.items():
        if axis != 'literacy_verified' or source in ('CHARLS', 'MHAS'):
            for level in levels:
                yield axis, level


def summarize(source, pair, scores_sample):
    import numpy as np
    frame = scores_sample
    _need(source in FORMS and len(frame) == 32 and len(pair) == 2, 'G19 incomplete roster')
    if 'db' in frame:
        _need(frame.db.notna().all() and frame.db.eq(source).all(), 'G19 source mismatch')
    if 'person' in frame:
        _need(frame.person.notna().all() and frame.person.is_unique, 'G19 duplicated participants')
    masks = {(a, b): m for a, b, m in _masks(frame)}
    _need(all(set(part) == {a + ':' + b for a, b in masks} for part in pair), 'G19 panels')
    known = ('literacy_verified' in frame
             and frame.literacy_verified.dropna().isin([0, 1]).all()
             and frame.literacy_verified.notna().any())
    _need(frame.y.isin([0, 1, 2]).all() and frame.BDR_2.notna().all()
          and frame.BDR_2.between(0, 1).all(), 'G19 eligibility or sealed scores')
    y = frame.y.eq(2).to_numpy(dtype=bool)
    probs = frame.BDR_2.to_numpy(dtype=float)
    basis = [np.ones(32, dtype=bool)]
    rows = {}
    for key in _keys(source):
        a, b = key
        row = dict.fromkeys(FIELDS, '')
        row.update(source=source, questionnaire=FORMS[source], stratum=a, level=b,
                   shap_status='unavailable', auc_status='not_released')
        rows[key] = row
    # Prioritise the larger margins within an axis. Never inspect outcomes to select margins.
    for key in sorted(rows, key=lambda k: (list(LEVELS).index(k[0]), -int(masks[k].sum()) if k in masks else 0)):
        a, b = key
        row = rows[key]
        if a == 'literacy_verified' and not known:
            continue
        mask = masks[key]
        values = np.zeros(7)
        for part, m in zip(pair, np.split(mask, 2)):
            n, sums = part[a + ':' + b]
            v = np.asarray(sums, dtype=float)
            _need(n == int(m.sum()) and v.shape == (7,) and np.all((v >= 0) & (v <= n)),
                  'G19 checkpoint mismatch')
            values += v
        if mask.sum() < 10:
            row['shap_status'] = 'insufficient_or_empty'
            continue
        if not _safe_to_add(basis, mask):
            row['shap_status'] = 'complementary_suppression'
            continue
        row['people_band'] = '10-99'
        if values.sum() > 0:
            row['shap_status'] = 'estimated'
            row.update(zip(SHARES, np.round(values / values.sum(), 4).tolist()))
        else:
            row['shap_status'] = 'undefined_zero_total'
        pos, neg = probs[mask & y], probs[mask & ~y]
        if min(len(pos), len(neg)) >= 10:
            diff = pos[:, None] - neg
            row.update(auc_status='estimated', sample_AUC_BDR_2=round(float(
                ((diff > 0) + .5 * (diff == 0)).mean()), 4))
        else:
            row['auc_status'] = 'insufficient_class_support'
    return list(rows.values())


def _fraction(x):
    n = float(x)
    return math.isfinite(n) and 0 <= n <= 1 and n == round(n, 4) and str(x) == str(n)


def validate(rows):
    """Only fixed panels, bands, aggregate shares and eligible AUC may be released."""
    expected = {(s, a, b) for s in FORMS for a, b in _keys(s)}
    for r in rows:
        _need(set(r) == set(FIELDS), 'G19 export fields')
        key = r['source'], r['stratum'], r['level']
        _need(key in expected and r['questionnaire'] == FORMS[key[0]], 'G19 duplicate/unknown panel')
        expected.remove(key)
        shap, auc = r['shap_status'], r['auc_status']
        if shap in ('unavailable', 'insufficient_or_empty', 'complementary_suppression'):
            _need(r['people_band'] == '' and auc == 'not_released', 'G19 suppressed panel')
        else:
            _need(shap in ('estimated', 'undefined_zero_total') and r['people_band'] == '10-99'
                  and auc in ('estimated', 'insufficient_class_support'), 'G19 panel status')
        if shap == 'estimated':
            _need(all(_fraction(r[k]) for k in SHARES)
                  and abs(sum(float(r[k]) for k in SHARES) - 1) <= .000351, 'G19 shares')
        else:
            _need(all(r[k] == '' for k in SHARES), 'G19 suppressed shares')
        _need(_fraction(r['sample_AUC_BDR_2']) if auc == 'estimated' else r['sample_AUC_BDR_2'] == '',
              'G19 invalid AUC')
    _need(not expected, 'G19 missing panel disposition')
