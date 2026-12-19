"""Local two-site verification. No identifiers, labels, probabilities, per-person
digests or feature values are included in the transfer. A nonmatch is inconclusive.
"""
import hashlib, json, re, secrets
import numpy as np
import pandas as pd

VERSION='T1-BDR-18-CHARLS-v2'
KEY=['person','family','household']
FORMS=('cesd_affect_after_FI','cesd_somatic_after_FI')
N=3589
NR=7169
GROUPS=108  # Per score channel: affect, somatic, then calibrated person.
TOTAL_GROUPS=(len(FORMS)+1)*GROUPS
SHIFTS=128
class Stop(Exception):pass
def need(x,code):
    if not x:raise Stop(code)
def code_bytes(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def ishex(s):return type(s)==str and re.fullmatch('[0-9a-f]{64}',s) is not None

def layout(cn):
    need(len(cn)==NR and not cn[KEY].isna().any().any() and
         not cn.duplicated(KEY[:2]).any() and set(cn.family)==set(FORMS),'CHINA_FORMS')
    need(all(isinstance(x,str) and x for k in KEY for x in cn[k]),'KEY_TYPES')
    need(cn.person.nunique()==N and cn.groupby('person').household.nunique().eq(1).all(),'CHINA_HOUSEHOLDS')
    need(tuple(int(cn.family.eq(f).sum()) for f in FORMS)==(3583,3586)
         and int(cn.groupby('person').size().eq(2).sum())==3580,'CHINA_FULL')
    return cn[KEY].reset_index(drop=True).sort_values(KEY).index.to_numpy()

def roster(cn,salt):
    ix=layout(cn)
    return sha(salt+code_bytes(cn.iloc[ix][KEY].to_numpy().tolist()))
def target(cn,lab,salt):
    ix=layout(cn)
    p=cn.iloc[ix].person.drop_duplicates()
    need(lab.index.is_unique and len(lab)==N and set(lab.index)==set(p) and lab.isin([0,1,2]).all(),'LABEL_SCOPE')
    return sha(salt+code_bytes(list(zip(p,map(int,lab.reindex(p))))))

def _group(vals,salt,k):
    """128 fixed independent grids, identical on both sites for a given salt."""
    need(33<=len(vals)<=34,'CROSS_GROUP')
    # SHAKE specifies the byte stream. Explicit endianness and a 53-bit
    # dyadic fraction remove any dependency on a particular RNG or platform.
    seed=salt+code_bytes([VERSION,'shift',k])
    stream=hashlib.shake_256(seed).digest(8*SHIFTS*len(vals))
    words=np.frombuffer(stream,dtype='<u8').reshape(SHIFTS,len(vals))
    shifts=(words>>11).astype(np.float64)*(2.**-53)
    bins=np.floor(vals[None,:]*10001.+shifts).astype('<i4')
    prefix=salt+code_bytes([VERSION,'digest',k])
    return [sha(prefix+j.to_bytes(2,'little')+row.tobytes()) for j,row in enumerate(bins)]

def checks(cn,pred,salt):
    ix=layout(cn)
    need(len(pred)==len(cn) and pred.columns.is_unique and set(KEY+['raw_p2','person_p2'])<=set(pred),'PREDICTION_SCHEMA')
    d=pred.reset_index(drop=True).iloc[ix]
    need(d[KEY].reset_index(drop=True).equals(cn[KEY].iloc[ix].reset_index(drop=True)),'CROSS_ROW_ORDER')
    need(d.groupby('person').person_p2.nunique(dropna=False).eq(1).all(),'CROSS_PERSON_REPEAT')
    raw=d.raw_p2.to_numpy(float)
    pc=d.loc[~d.person.duplicated(),'person_p2'].to_numpy(float)
    need(np.isfinite(raw).all() and np.isfinite(pc).all() and np.min(raw)>=0 and np.max(raw)<=1
         and np.min(pc)>=0 and np.max(pc)<=1,'CROSS_INVALID')
    # Each channel uses all its available scores in roster order. Group
    # boundaries and shifts never depend on the values or their differences.
    # A group must match on one common grid for all 33 or 34 people. Each
    # coordinate then shares a bin of width 1/10001 on the two sites.
    channels=[raw[d.family.eq(form).to_numpy(bool)] for form in FORMS]+[pc]
    need(tuple(map(len,channels))==(3583,3586,N),'CROSS_CHANNELS')
    out=[]
    for channel in channels:
        for vals in np.array_split(channel,GROUPS):
            out.append(_group(vals,salt,len(out)))
    return out

def make(old):
    salt=secrets.token_bytes(32)
    cn=old['cn']
    p=old['pred'].reset_index(drop=True)

    record=dict(version=VERSION,salt=salt.hex(),fit=old['fit'],weight=old['weight'],
                roster=roster(cn,salt),labels=target(cn,old['labels'],salt),groups=checks(cn,p,salt))
    record['checksum']=sha(code_bytes(record))
    validate(record)
    return record
def validate(obj):
    need(type(obj)==dict and set(obj)=={'version','salt','fit','weight','roster','labels','groups','checksum'}
         and obj['version']==VERSION and all(ishex(obj[k]) for k in ('salt','fit','weight','roster','labels','checksum')),'REFERENCE_FORMAT')
    need(obj['checksum']==sha(code_bytes({k:v for k,v in obj.items() if k!='checksum'})),'REFERENCE_CHANGED')
    z=obj['groups']
    need(type(z)==list and len(z)==TOTAL_GROUPS and all(type(g)==list and len(g)==SHIFTS and all(map(ishex,g)) for g in z),'REFERENCE_GROUPS')
def verify_fit(obj,cn,fit,weight):
    validate(obj)
    need(obj['weight']==weight,'T1_WEIGHT_CHANGED')
    need(obj['roster']==roster(cn,bytes.fromhex(obj['salt'])),'T1_KEY_MISMATCH')
    need(obj['fit']==fit,'T1_FITTED_CORE_MISMATCH')
def verify_values(obj,cn,pred):
    validate(obj)
    actual=checks(cn,pred,bytes.fromhex(obj['salt']))
    need(all(any(a==b for a,b in zip(ga,gb,strict=True)) for ga,gb in zip(actual,obj['groups'],strict=True)),
         'T1_PREDICTION_BOUNDS_NOT_PROVEN')
def verify_labels(obj,cn,labels):
    validate(obj)
    need(obj['labels']==target(cn,labels,bytes.fromhex(obj['salt'])),'T1_TARGET_MISMATCH')
