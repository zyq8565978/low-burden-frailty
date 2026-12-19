"""Cross-national and longitudinal comparisons for Figure 3, scheme A.
Source estimates and paired differences are selected separately by their analytic stratum.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v8 import *

MODELS = ('BR','BDR')
EQ='equal_questionnaire_raw'
def rows(frame,**filters):
    for col,val in filters.items():
        frame=frame[frame[col].eq(val)]
    return frame

def ci(frame,**filters):
    part=rows(frame,**filters)
    require(len(part)==1,'Unique interval row '+str(filters))
    r=part.iloc[0]
    vals=[float(r[q]) for q in ['estimate','lower95','upper95']]
    require(vals[1]<=vals[0]<=vals[2] and (r.valid if 'valid' in r else r.valid_draws)==1000 and
            r.get('status','estimated')=='estimated','Complete interval from 1,000 resamples')
    return vals

def compare(delta,x,y,tol):
    require(abs((x-y)-delta) < tol+1e-9, 'Direction and released precision of paired contrast')

def load():
    tr=rows(table('T1_training_source_CIs.csv'),source_table='matched_country',layer=EQ)
    alg=rows(table('T1_algorithm_and_paired_CIs.csv'),layer=EQ)
    local=rows(table('C9_local10_comparison.csv'),arm='BDR')
    score=table('prospective_vs_concurrent.csv')
    gains=table('prospective_increment.csv')
    country_lookup={'ELSA':'England','HRS':'United States','MHAS':'Mexico',
                    'mean_single':'Single-country mean','pooled':'18-country pooled'}
    single=tr.loc[tr.input.eq('BDR') & (tr.measure.isin(['ELSA','HRS','MHAS']) |
             tr.measure.str.startswith('SHARE-'))].sort_values('estimate',ascending=False)
    check(single.measure.nunique()==len(single)==18 and single.measure.str.startswith('SHARE-').sum()==15,
          'Scheme A country pairs: 15 SHARE countries plus England, United States and Mexico')
    cross=[]
    for key0 in single.measure.tolist()+['mean_single','pooled']:
        label=country_lookup.get(key0,key0.split(': ')[-1])
        m1,m2=[ci(tr,input=m,measure=key0) for m in MODELS]
        cross.append(dict(population=label,source=key0,model_I=m1,model_II=m2))
    check([r['population'] for r in cross[:18]]==['Belgium','Mexico','United States','Estonia',
        'Germany','Czech Republic','Spain','Israel','Italy','England','Luxembourg','Austria',
        'Greece','France','Sweden','Denmark','Switzerland','Croatia'] and
        all(r['model_I'][0]<r['model_II'][0] for r in cross) and
        cross[0]['model_II'][0]==.786 and cross[17]['model_II'][0]==.650 and
        cross[-1]['model_II']==[.817,.802,.832] and cross[-1]['model_I'][0]==.760,
        'Scheme A: exact 18-country ordering and two separate summaries')
    delta=[ci(tr,input=m,measure='delta') for m in MODELS]
    for d0,m in zip(delta,('model_I','model_II')):
        compare(d0[0],cross[-1][m][0],cross[-2][m][0],.0015)
    check(delta==[[.104,.095,.112],[.078,.072,.084]],
          'Scheme A: direct paired estimates of pooled minus single-country mean')
    benchmark=[]
    for name in ('TabPFN','XGBoost','LightGBM','CatBoost'):
        pair=[ci(alg,algorithm=name,input=m,measure='AUROC',source_table='matched_algorithms') for m in MODELS]
        deltas=[] if name=='TabPFN' else [ci(alg,input=m,measure=m+' TabPFN minus '+name,source_table='matched_paired') for m in MODELS]
        if deltas:
            for j,label in enumerate(('model_I','model_II')):
                compare(deltas[j][0],benchmark[0][label][0],pair[j][0],.0015)
        benchmark.append(dict(algorithm=name,model_I=pair[0],model_II=pair[1],TabPFN_minus_comparator=deltas))
    check(all(benchmark[0][m]==cross[-1][m] for m in ('model_I','model_II')) and
          [(r['model_II'][0],r['model_I'][0]) for r in benchmark]==[(.817,.760),(.814,.758),(.809,.756),(.796,.752)],
          'Scheme A: four algorithms, two model families and six paired differences')
    check(len(local)==3 and local['model_role'].eq('revised_stratified_three_class').all() and
          local['people_band'].eq('1200-1299').all() and local['valid_replicates'].eq(1000).all() and
          local['status'].eq('paired fixed fits').all(),'Scheme A: paired local-10% experiment, distinct evaluation subset')
    local=local.set_index('questionnaire',verify_integrity=True)
    transfer=[]
    for idx,label in (('cesd_affect_after_FI','Affective items'),('cesd_somatic_after_FI','Somatic items'),
        ('PERSON: local mean raw; frozen international calibrated','Person-level')):
        r=local.loc[idx]
        delta0=[float(r[x]) for x in ('local_minus_international','lower','upper')]
        require(delta0[1]<=delta0[0]<=delta0[2],'Local comparison interval')
        compare(delta0[0],r.local_AUC,r.international_AUC,.00015)
        transfer.append(dict(unit=label,score_definition=idx,people_band=r.people_band,international=r.international_AUC,
                    local=r.local_AUC,local_minus_international=delta0))
    check([(num(r['international']),num(r['local'])) for r in transfer]==
          [('0.785','0.774'),('0.805','0.813'),('0.797','0.802')] and
          [contrast(r['local_minus_international'],True) for r in transfer]==
          ['−0.010 [−0.033, +0.012]','+0.008 [−0.014, +0.028]','+0.005 [−0.016, +0.025]'],
          'Scheme A: Chinese local-10% paired AUROCs, differences and CIs before rounding')
    def early(evaluation,unit,label):
        k=dict(evaluation=evaluation,unit=unit,level='personal' if unit=='person' else 'raw')
        subset=rows(score,**k)
        require(subset.people_band.nunique()==1 and rows(gains,**k).people_band.eq(subset.people_band.iloc[0]).all(),
                'Matched earlier-wave population ranges')
        b,m=[ci(subset,arm=u) for u in ('early_BD','early_BDR')]
        contrast0=ci(gains,comparison='early_BDR minus early_BD',**k)
        compare(contrast0[0],m[0],b[0],.00015)
        r=dict(label=label,source_unit=unit,people_band=subset.people_band.iloc[0],baseline=b,model_II=m,early_gain=contrast0)
        if evaluation=='China':
            r['concurrent']=ci(subset,arm='same_visit_BDR')
        return r
    cn=[early('China',unit,label) for unit,label in [
        ('equal weight across supported source/questionnaires','Equal-weight'),
        ('person','Person-level'),('CHARLS / cesd_somatic_after_FI','Somatic items'),
        ('CHARLS / cesd_affect_after_FI','Affective items')]]
    check(all(r['people_band']=='2000-2099' and num(r['baseline'][0])=='0.713' for r in cn) and
          [num(r['model_II'][0]) for r in cn]==['0.748','0.750','0.757','0.739'] and
          [num(r['concurrent'][0]) for r in cn]==['0.801','0.801','0.808','0.793'] and
          [num(r['early_gain'][0],True) for r in cn]==['+0.035','+0.037','+0.044','+0.026'] and
          contrast(cn[0]['early_gain'])=='+0.035 [0.026, 0.044]',
          'Scheme A: CHARLS four levels, 12 anchored AUROCs and four paired changes')
    overseas=[]
    for cohort,form,file in (('HRS','conscientiousness','HRS_time.csv'),('ELSA','swls','ELSA_time.csv'),
                            ('SHARE','casp_realisation','SHARE_verified_time.csv'),('MHAS','swls','B_MHAS_timing.csv')):
        row=early('overseas_test',cohort+' / '+form,cohort)
        time=rows(table(file),source=cohort)
        require(len(time)==1,'One timing record')
        row['months']=int(time.iloc[0]['median' if cohort=='MHAS' else 'median_months'])
        overseas.append(row)
    check([r['months'] for r in overseas]==[49,23,24,36] and [contrast(r['early_gain']) for r in overseas]==
       ['+0.025 [0.008, 0.043]','+0.030 [−0.006, 0.068]','+0.020 [0.013, 0.027]','+0.032 [0.013, 0.050]'],
       'Scheme A: four prespecified overseas intervals and corresponding earlier-wave paired changes')
    return dict(countries=cross,pooled_minus_country_mean=delta,algorithms=benchmark,
                local10=transfer,China=cn,overseas_test=overseas,
                interval_order='Estimate, lower 95% limit, upper 95% limit',
                algorithm_contrast='TabPFN minus each comparator within the same predictor set, using the paired source rows.',
                person_local10='International calibrated probabilities and local mean raw probabilities.',
                rounding='Decimal half-up presentation. Plot coordinates use released source precision.')

def contrast(r,signed_ci=False):
    return f'{num(r[0],True)} [{num(r[1],signed_ci)}, {num(r[2],signed_ci)}]'

