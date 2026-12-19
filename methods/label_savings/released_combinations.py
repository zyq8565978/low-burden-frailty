"""Reproduce the retrospective answer from two public, human-released aggregate tables."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/'lqr_fi_extensions_coalition_resume_20261208'/'SAFE_LQR_FI_COALITION_REPAIR.zip'


def calculate():
    with zipfile.ZipFile(ARCHIVE) as z:
        receipt=json.loads(z.read('MEMBER_SHA256.json'))
        def rows(k):
            data=z.read(k)
            if hashlib.sha256(data).hexdigest()!=receipt[k]:raise ValueError('Release checksum mismatch')
            return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
        sizes={r['mask']:r['selected_people'] for r in rows('coalition_manifest.csv') if r['setting']=='A' and r['game']=='BDR'}
        scores={ (r['setting'],r['mask']):r for r in rows('coalition_performance.csv') if r['setting'] in ('A','C') and r['game']=='BDR' and r['unit']=='equal_questionnaire_raw'}
    lo,hi=map(int,sizes['15'].split('-'));out=[]
    for mask in sorted(sizes,key=int):
        x,y=map(int,sizes[mask].split('-')); r=scores['A',mask]
        low,high=((0,0) if mask=='15' else ((1-y/lo)*100,(1-x/hi)*100))
        out.append(dict(sources=r['coalition'],training_people=sizes[mask],saved_pct_lower=round(low,2),
                    saved_pct_upper=round(high,2),primary_AUROC=r['estimate'],lower95=r['lower95'],
                    upper95=r['upper95'],second_seed_AUROC=scores['C',mask]['estimate']))
    if len(out)!=15 or scores['A','15']['estimate']!='0.817':raise ValueError('Wrong frozen endpoint or scheme')
    return out


if __name__=='__main__':
    out=calculate()
    with (HERE/'released_15_combinations.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
