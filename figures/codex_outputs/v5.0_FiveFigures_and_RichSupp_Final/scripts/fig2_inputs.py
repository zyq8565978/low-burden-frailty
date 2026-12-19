"""Offline v3 production. Run in place with Python -I -B -X utf8."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common_v5 import *

ROW_NAMES=('Affective items','Somatic items','Equal-weight')
LAYERS=('cesd_affect_after_FI','cesd_somatic_after_FI','equal_questionnaire_raw')
EARLY=('CHARLS / '+LAYERS[0],'CHARLS / '+LAYERS[1],'equal weight across supported source/questionnaires')
FILES={'tasks':'T1_three_class.csv','key':'Table2_country_comparison.csv','alg':'matched_algorithms.csv',
       'paired':'matched_paired.csv','train':'T1_training_source_CIs.csv','early':'prospective_vs_concurrent.csv',
       'increment':'prospective_increment.csv'}
def frozen():
    idx=table('Figure2_Frozen_Source_Map.csv').set_index('source',verify_integrity=True)
    dfs={}
    for key,name in FILES.items():
        if key in ('early','increment'):
            # Same data as the verified prospective copies under Fig6. No extra file is read.
            ref={'early':'d1cbdacfad21ebff890d22520edf7d42280a85df2887dcb1f1e4d968b3315bd3','increment':'b2c468e7d2f8433840b2c37f7b3c295246cebce7946f3044ad6a0ca5df480ab5'}[key]
        else:
            ref=idx.loc[key,'sha256']
            require(Path(idx.loc[key,'project_path']).name==name,'Filename in frozen map')
        buf=raw(name)
        check(sha(buf)==ref,'FINAL-T1 source SHA-256 '+name)
        dfs[key]=pd.read_csv(io.BytesIO(buf))
    return dfs
def pick(d,**filters):
    rows=d
    for name,v in filters.items():
        rows=rows[rows[name].eq(v)]
    require(len(rows)==1,'Unique row '+str(filters))
    row=rows.iloc[0]
    for key in ('valid','valid_draws'):
        if key in row.index:require(row[key]==1000,'Valid resampling count')
    if 'status' in row.index:require(row.status=='estimated','Available estimate')
    return row
def fmt(x):
    return str(Decimal(str(x)).quantize(Decimal('0.001'),rounding=ROUND_HALF_UP))
def extract(scheme):
    require(scheme in (1,2),'Scheme index')
    data=frozen()
    def cell(key,cols=('estimate','lower95','upper95'),**sel):
        row=pick(data[key],**sel)
        z=[float(row[f]) for f in cols]
        require(np.isfinite(z).all() and z[1]<=z[0]<=z[2],'Ordered interval')
        return dict(values=z,kind='95% CI',source=FILES[key],csv_record=int(row.name)+1,selector=sel)
    def earlier(i,gain):
        sel=dict(evaluation='China',unit=EARLY[i],people_band='2000-2099',level='raw')
        if gain:return cell('increment',comparison='early_BDR minus early_BD',**sel)
        return cell('early',arm='early_BDR',**sel)
    def matched(arm,row):
        return cell('alg',algorithm='TabPFN',input=arm,measure='AUROC',layer=row)
    def training(arm,row,metric):
        return cell('train',source_table='matched_country',input=arm,layer=row,measure=metric)
    def paired(row,metric):
        return cell('paired',layer=row,measure=metric)
    # Compute summaries only where the release has no formal equal-weight estimate.
    def descript(task):
        original=[cell('tasks',model='BDR',unit=layer,task=task,people_band='3500-3599') for layer in LAYERS[:2]]
        pts=[Decimal(str(c['values'][0])) for c in original]
        return dict(values=[float(sum(pts)/2),float(min(pts)),float(max(pts))],kind='two-set range',
            source=FILES['tasks'],csv_record=[c['csv_record'] for c in original],selector={'task':task,'statistic':'mean and range of two released estimates'})
    A=[];B=[];C=[]
    for i,row in enumerate(LAYERS):
        sel=dict(scenario='A_country_matched',input='BDR',target='MM',layer=row,comparison_set='full',representation='T1',comparison_units=18)
        full=cell('key',('pooled','pooled_lo','pooled_hi'),**sel)
        check(full['values']==matched('BDR',row)['values']==training('BDR',row,'pooled')['values'],
              'Model II pooled AUROC and CI agree across three frozen tables: '+row)
        if i<2:
            require(full['values']==cell('tasks',model='BDR',unit=row,task='frail vs rest',people_band='3500-3599')['values'],'Frailty task agreement')
        br=matched('BR',row)
        check(br['values']==training('BR',row,'pooled')['values'],'Model I AUROC and CI agree across frozen tables: '+row)
        gain1=paired(row,'BR minus B')
        gain2=paired(row,'BDR minus BD')
        if scheme==1:
            A.append([descript(task) if i==2 else cell('tasks',model='BDR',unit=row,task=task,people_band='3500-3599')
                      for task in ('low vs rest','prefrail vs rest')]+[full])
            B.append([gain1,gain2,paired(row,'BDR history versus current only')])
        else:
            A.append([earlier(i,False),br,matched('BDR',row)])
            B.append([earlier(i,True),gain1,gain2])
        crow=[]
        for arm,difference,base in [('BR','delta','mean_single'),('BDR','delta','mean_single'),('BDR','pooled_minus_best','best_single')]:
            z=training(arm,row,difference)
            ref=training(arm,row,base)
            if arm=='BDR':
                related=cell('key',(difference,difference+'_lo',difference+'_hi'),**sel)
                require(z['values']==related['values'],'Cross-national paired CI cross-check')
            numerator=Decimal(str(z['values'][0]))
            denominator=Decimal(str(ref['values'][0]))
            z['relative_pct']=str((numerator*100/denominator).quantize(Decimal('.1'),rounding=ROUND_HALF_UP))
            z['comparator']=base
            z['denominator']=float(denominator)
            z['denominator_record']=ref['csv_record']
            crow.append(z)
        C.append(crow)
    # Work-order targets are for testing only. Rendering consumes CSV-based cells above.
    exp_a1=['749/664/838 806/790/821 809/793/824','782/704/861 822/807/837 825/810/840','766/749/782 814/806/822 817/802/832']
    exp_b1=['099/085/113 039/033/045 015/009/022','130/115/146 055/048/062 010/005/016','114/100/130 047/041/053 013/008/019']
    exp_a2=['739/713/762 745/725/763 809/793/824','757/733/779 776/759/793 825/810/840','748/724/769 760/743/777 817/802/832']
    exp_b2=['026/017/035 099/085/113 039/033/045','044/033/055 130/115/146 055/048/062','035/026/044 114/100/130 047/041/053']
    exp_c=['104/094/113 077/071/083 031/021/036','103/094/111 079/074/085 031/022/038','104/095/112 078/072/084 031/022/037']
    targets=(exp_a1,exp_b1,exp_c) if scheme==1 else (exp_a2,exp_b2,exp_c)
    for p,(panel,expected) in enumerate(zip([A,B,C],targets)):
        actual=[]
        for row in panel:
            actual.append(' '.join('/'.join(fmt(x).removeprefix('0.') for x in rec['values']) for rec in row))
        check(actual==expected,f'Scheme {scheme} panel {"abc"[p]}: all nine estimates and 18 limits at three decimals',triples=actual)
    ratios=[z['relative_pct'] for row in C for z in row]
    check(ratios=='16.2 10.5 4.0 15.3 10.6 3.9 15.8 10.6 3.9'.split(),f'Scheme {scheme}: all nine descriptive relative gains',relative=ratios)
    return A,B,C
