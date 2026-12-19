"""On the licensed researcher's machine only, after the V3/V4 local checks.

Rebuild the T1 representation used by the A4 *companion* model. No model
fitting, evaluation labels, performance reporting, or export in this adapter.
"""
import hashlib
import io
import os
import sys
from pathlib import Path

V2 = "lqr_fi_joint_gain_v2_representation"
FILES = [V2 + "/" + name + "_v2.py" for name in ("catalog", "forms", "native", "represent")]
SOURCES = ("HRS", "ELSA", "SHARE", "MHAS")
KEY = ["person", "family", "household"]
ROLES = ("ICL", "reserved_weight_update", "validation", "test")


def _countries(d):
    # analysis21.official_country: require the same native/harmonised checks.
    import pandas as pd
    from cohort_data import load_table, idstr, vl, num
    from private_cache import get
    ids = pd.Index(d.loc[d.db.eq("SHARE"), "person"].unique(), name="person")

    def official(fid):
        a = load_table(fid, ["mergeid", "country"])
        b = pd.Series(num(a.country).to_numpy(), index="SHARE:" + idstr(a.mergeid))
        by = b[b.index.isin(ids)].groupby(level=0)
        return by.first().reindex(ids), by.nunique().gt(1).reindex(ids, fill_value=False)

    orig, dup1 = official("F13222")
    native, dup2 = official("F13393")
    cached = get("people_SHARE", columns=["person", "country"]).set_index("person", verify_integrity=True).country
    old = num(cached.reindex(ids))
    mismatch = ~(old.eq(orig) | (old.isna() & orig.isna()))
    codes = {int(float(k)): f"SHARE-{int(float(k))}: {str(v).strip()}"
             for k, v in vl("F13222", "country").items() if 10 <= pd.to_numeric(k, errors="coerce") <= 99}
    conflict = (orig.notna() & native.notna() & orig.ne(native)) | dup1 | dup2 | mismatch
    mapped = orig.where(orig.isin(codes) & ~conflict).map(codes)
    return d.person.map(mapped).fillna("SHARE: country not verified").where(d.db.eq("SHARE"), d.db)


def _history(h, source, rows):
    import pandas as pd
    from represent_v2 import build
    from native_v2 import Reader
    print("T1 questionnaire history:", source, flush=True)
    # The other candidate's prof_* summary is not a T1 input.
    try:
        tagged = build(h, source, rows, include_profile=False)[0]
    finally:
        Reader.table.cache_clear()
    # Match operator_v2.cache_features' parquet round trip without writing plaintext.
    df = pd.read_parquet(io.BytesIO(tagged.to_parquet(index=False))).reset_index(drop=True)
    if (df[KEY + ["role"]].isna().any().any() or df.duplicated(KEY[:2]).any()
            or not all(df[k].map(lambda v: isinstance(v, str)).all() for k in KEY)
            or {"fi", "stage"}.intersection(df)):
        raise ValueError("Invalid T1 roster or unmasked outcome: " + source)
    return df.astype(dict.fromkeys(KEY, object), copy=False)


def _split(d, cn):
    # b_scores.draw -> overnight_models.base_roles -> aux_replay.design.
    import numpy as np
    import pandas as pd
    def draw(key):
        digest = hashlib.sha256(("GAO_AUXILIARY_HH_13|" + key).encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    u = d.household.map(draw)
    d["split"] = np.select([u < .10, u < .40, u < .65], ROLES[:3], default=ROLES[3])
    cn = cn.assign(nation="CHARLS", split="China")
    for k in ("person", "household"):
        if (d[k].isna().any() or cn[k].isna().any() or d.groupby(k).split.nunique().max() != 1
                or not set(d[k]).isdisjoint(cn[k])):
            raise ValueError("Invalid A4 role isolation: " + k)
    if set(d.split) != set(ROLES):
        raise ValueError("A4 role missing")
    t = d[d.split.eq("ICL")].reset_index(drop=True)
    q = pd.concat([d[d.split.isin(["validation", "test"])], cn], ignore_index=True)
    if any(z.duplicated(KEY[:2]).any() for z in (t, q)):
        raise ValueError("Duplicate participant/questionnaire")
    return t, q


def _matrices(h, t, q):
    # aux_next.aux_matrices -> analysis_v2.mat(BDR, T1). Select on ICL only.
    import numpy as np
    xs, cats, meta = h.matrices(t, [q], "BDR", True)
    hx = sorted(k for k in t if k.startswith("hx_") and
                (t[k].nunique(dropna=True) > 1 or (t[k].notna().any() and t[k].isna().any())))
    names = tuple(meta["columns"] + hx)
    if len(names) != 58 or len(set(names)) != 58:
        raise ValueError("A4/BDR input schema changed")
    xt, xq = [np.column_stack((x, z.reindex(columns=hx).to_numpy(float)))
              for x, z in zip(xs, (t, q))]
    y = t.person.map(h.labels(t.person.unique(), SOURCES)).to_numpy(int)
    if set(y) != {0, 1, 2} or any(np.isinf(x).any() for x in (xt, xq)):
        raise ValueError("Invalid ICL labels or non-finite feature values")
    return t, q, xt, xq, y, cats, names


def run(root, skill, config):
    import pandas as pd
    if "human_train" not in sys.modules:
        raise RuntimeError("Run the authorised V3/V4 base stage first")
    import human_train as h
    import cohort_data
    if Path(cohort_data.SKILL).resolve() != Path(skill).resolve():
        raise ValueError("V3 and V2 must use the same local catalogue")
    os.environ["PIG_SKILL_DIR"] = str(skill)
    sys.path.insert(0, str(Path(root) / V2))
    units = config["units"]
    if len(set(units)) != 18 or len(units) != 18:
        raise ValueError("Expected the reviewed list of 18 countries")
    dev = pd.concat([h.records(s) for s in SOURCES], ignore_index=True)
    dev = dev[h.valid_scope(dev)].reset_index(drop=True)
    ch = h.records("CHARLS")
    ch = ch[h.valid_scope(ch) | ch.MM12.eq(1)].reset_index(drop=True)
    cn = ch[h.valid_scope(ch)].reset_index(drop=True).assign(role="external")
    h.index_rows(dev)
    if set(cn.family) != {"cesd_affect_after_FI", "cesd_somatic_after_FI"}:
        raise ValueError("CHARLS questionnaire roster changed")
    d = pd.concat([_history(h, s, dev[dev.db.eq(s)].reset_index(drop=True))
                   for s in SOURCES], ignore_index=True)
    d["nation"] = _countries(d)
    d = d[d.nation.isin(units)].reset_index(drop=True)
    if set(d.nation) != set(units):
        raise ValueError("The original 18 countries are not present")
    t, q = _split(d, _history(h, "CHARLS", cn))
    return _matrices(h, t, q)
