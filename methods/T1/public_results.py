"""Public archive → bounded, publication-facing tables. Does not import the research operator."""
import csv,hashlib,io,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;TOP=HERE.parent; V22=TOP/'lqr_fi_joint_gain_v2_2_final_optimization'
EQ='equal_questionnaire_raw'
KEY=('pooled','mean_single','delta','best_single','pooled_minus_best')
def one(rows):assert len(rows)==1;return rows[0]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvrows(v):return list(csv.DictReader(io.StringIO(v.decode('utf-8-sig'))))
def load_zip(p):
    with zipfile.ZipFile(p) as z:
        manifest=json.loads(z.read('MANIFEST_SHA256.json'));assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
        return {n:csvrows(z.read(n)) for n in manifest if n.endswith('.csv') and '/' not in n}
def export(out,name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def collect():
    up=json.loads((V22/'prior_receipts.json').read_text(encoding='utf8'));src={}
    for k,base in [('V2','lqr_fi_joint_gain_v2_representation'),('V2.1','lqr_fi_joint_gain_v2_1_country_budget_population')]:
        m=up['releases'][k];p=TOP/base/m['name'];assert sha(p)==m['sha256'];src[k]=load_zip(p)
    old,new=src.values()
    def subset(rows,**kw):return [r for r in rows if all(r[k]==v for k,v in kw.items())]
    sel=dict(scenario='A_country_matched',input='BDR',target='MM',seed='0',budget='0',representation='T1',comparison_set='full')
    main=subset(new['all_joint_gain_summary.csv'],**sel)
    detail=subset(new['country_joint_single_results.csv'],**sel)
    reg=subset(new['experiment_registry.csv'],**sel);units=[r['arm'] for r in reg if r['arm']!='pooled']
    assert len(units)==len(set(units))==18 and len(main)==5
    roles=one([r for r in reg if r['arm']=='pooled'])
    china={r['measure']:r for r in subset(new['population_characteristics.csv'],population='MM China evaluation',source='CHARLS')}
    pop=[dict(population='18-country training',unique_people=roles['train_people_band'],questionnaire_rows=roles['train_form_rows_band'],notes='Development participants'),dict(population='18-country calibration',unique_people=roles['development_calibration_people_band'],questionnaire_rows='',notes='Separate development calibration role'),dict(population='China evaluation',unique_people=china['eligible people']['count_band'],questionnaire_rows=china['questionnaire records']['count_band'],notes='Two Chinese item sets: affective and somatic'),dict(population='China: FI ≥0.20',unique_people=china['frail']['count_band'],questionnaire_rows='',notes=china['frail']['statistic']),dict(population='China: age, median; Q1; Q3',unique_people='',questionnaire_rows='',notes=china['age; median [Q1,Q3], years']['statistic'])]
    four=subset(old['external_joint_gain.csv'],phase='external',target='CHARLS',scope='all original evaluation people',layer=EQ)
    four=[r for r in four if r['quantity'] in ('pooled','HRS','ELSA','SHARE','MHAS',*KEY,'pooled_minus_SHARE')]
    assert len(subset(four,quantity='delta'))==4
    country=[r for r in detail if r['quantity'] in [*units,*KEY] or r['quantity'].startswith('pooled_minus_')]
    exclude=[r for r in new['country_eligibility.csv'] if r['role']=='all eligible modelling roles' and r['item']=='all' and r['eligibility']!='eligible']
    match=one([r for r in main if r['layer']==EQ]);assert (match['pooled'],match['mean_single'],match['delta'],match['pooled_minus_best'])==('0.817','0.739','0.078','0.031')
    q={};z=HERE/'FINAL_T1_REVIEWED_AGGREGATES.zip'
    if z.is_file():
        st=json.loads((HERE/'RUN_STATUS.json').read_text(encoding='utf8'));assert st['stage']=='DISCLOSURE_REVIEWED_RELEASED' and st['sha256']==sha(z)
        q=load_zip(z)
        for key in ('pooled','delta','pooled_minus_best'):
            r=one(subset(q['country.csv'],input='BDR',measure=key,layer=EQ))
            assert all(float(r[k])==float(match[kk]) for k,kk in [('estimate',key),('lower95',key+'_lo'),('upper95',key+'_hi')]),'primary not reproduced'
    return dict(main=main,country=country,units=units,reg=reg,pop=pop,four=four,exclude=exclude,local=q,old=old,new=new)
