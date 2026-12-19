"""Reason codes are item- and source-specific, including native Stata tagged-missing runs."""
import re
from functools import lru_cache
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
KIND={'observed':0,'unknown':1,'refusal':2,'skip':3,'not_applicable':4,'not_administered':5,
      'proxy':6,'technical':7,'ordinary_item_blank':8,'missing_reason_unspecified':9,
      'illegal_value':10,'missing_source_row':11,'publisher_imputed':12,'routing_unresolved':13}
def interpret(v):
    v=v.lower()
    if re.search(r'proxy|代答',v):return 'proxy'
    if re.search(r"don.t know|do not know|\bdk\b|不知道",v):return 'unknown'
    if re.search(r'refus|\brf\b|拒',v):return 'refusal'
    if re.search(r'not asked|not assess|not administered|schedule not applicable|not in phase|not in wave|not 65|lt 50|less than 50|not eligibl',v):return 'not_administered'
    if re.search(r'not applic|inapp|doesn.t do|not taking|no phone',v):return 'not_applicable'
    if re.search(r'skip|跳',v):return 'skip'
    if re.search(r'technical|error|equipment|invalid',v):return 'technical'
    if re.search(r'not answered|no answer|item nonresponse',v):return 'ordinary_item_blank'
    return 'missing_reason_unspecified'
def with_native_tags(fid,fields):
    from cohort_data import load_table,table_info
    from data import inside
    d=load_table(fid,fields); path=table_info(fid).get('missing_tags')
    if path:
        tags=pq.read_table(inside(path),filters=[('variable','in',fields)]).to_pandas()
        for k,t in tags.groupby('variable',sort=False):
            v=d[k].astype(object).to_numpy(copy=True)
            for row in t.itertuples():v[row.start_row_1based-1:row.end_row_1based]='.'+str(row.tag)
            d[k]=v
    return d
def reason(raw,good,f,k,offered=None):
    from cohort_data import vl
    txt=raw.astype('string')
    rr=np.full(len(raw),KIND['missing_reason_unspecified'],dtype=np.int8)
    for code,label in vl(f,k).items():
        if not str(code).lstrip('-').isdigit():
            hit=txt.eq('.'+str(code)).fillna(False).to_numpy(bool)
        else:
            hit=pd.to_numeric(raw,errors='coerce').eq(float(code)).to_numpy(bool)
        if hit.any():rr[hit]=KIND[interpret(label)]
    numer=pd.to_numeric(raw,errors='coerce')
    uncoded=numer.notna()&~good&~numer.isin([float(c) for c in vl(f,k) if str(c).lstrip('-').isdigit()])
    rr[uncoded.to_numpy(bool)]=KIND['illegal_value']
    if offered is not None:
        blank=raw.isna()&offered
        rr[blank]=KIND['ordinary_item_blank']
    rr[good.to_numpy(bool)]=0
    return rr
