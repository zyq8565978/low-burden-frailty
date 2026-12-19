"""Reconcile previously released clinical estimates. No estimation on individual records."""
from pathlib import Path
import hashlib, zipfile, io, json
import pandas as pd
R=Path(__file__).resolve().parent
dest=R/'clinical'
dest.mkdir(exist_ok=True)
def approved(fn,expected,manifest):
    source=R.parent/fn
    assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(source) as z:
        lookup=json.loads(z.read(manifest))
        assert set(z.namelist())==set(lookup)|{manifest}
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in lookup.items())
        return {k[:-4]:pd.read_csv(io.BytesIO(z.read(k))) for k in lookup if k.endswith('.csv') and k[:-4] in
                {'clinical','calibration','algorithms','paired','C9_calibration','C9_dca','C9_clinical_paired'}}
def save(n,x):
    print(n,len(x))
    x.to_csv(dest/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8g')
T=approved('lqr_fi_FINAL_T1_manuscript/FINAL_T1_REVIEWED_AGGREGATES.zip','29f96c18214c14188841de42ff77408d83b4f81a9fe1a8dc2f5a7908383467ed','MANIFEST_SHA256.json')
A=approved('completion_20261209/COMPANION_PARTIAL_55ca5839adc8.zip','f09f4cc8551e6041831fa90c358f3411ab2827b17d1de7c7123fb431f25131c7','MEMBER_SHA256.json')
meas=T['algorithms'].query("algorithm=='TabPFN' & input in ['BD','BDR'] & layer=='person_calibrated'")
save('T1_person',meas)
bins=T['calibration'].query("input in ['BD','BDR']").copy()
bins['observed_minus_predicted_pp']=(bins.observed-bins.predicted)*100
assert len(bins)==20 and (bins.observed.notna()==bins.predicted.notna()).all()
save('T1_calibration_bins',bins)
clinical=T['clinical'].query("input in ['BD','BDR']")
for k in ['capacity','development_miss_tolerance']:
    save('T1_'+k,clinical.loc[clinical.type==k].dropna(how='all',axis=1))
d=clinical.query("type=='DCA'").pivot(index='level',columns='input',values=['net_benefit','assess_all'])
d.columns=['_'.join(z) for z in d.columns]
d=d.reindex([i/100 for i in range(1,91)])
assert (d.assess_all_BDR-d.assess_all_BD).dropna().abs().max()<=.0001
d['difference_vs_baseline']=d.net_benefit_BDR-d.net_benefit_BD
d['difference_vs_all']=d.net_benefit_BDR-d.assess_all_BDR
print('T1 denominators',d.count().to_dict())
save('T1_DCA',d.reset_index())
key=['source','unit','scope','group','questionnaire','model','primary_panel']
dca=A['C9_dca'].query('primary_panel & risk_threshold == 0.5')
pair=A['C9_clinical_paired'].query("primary_panel & risk_threshold == 0.5 & comparison=='model_minus_all'")
b=A['C9_calibration'].query('primary_panel').merge(dca.drop(columns='status'),on=key,validate='1:1')
b=b.merge(pair,on=key+['risk_threshold'],validate='1:1')
assert len(b)==b.source.nunique()==5 and (b.NB-b.assess_all-b.absolute_NB_diff).abs().max()<.00016
save('A4_representative_forms',b)
