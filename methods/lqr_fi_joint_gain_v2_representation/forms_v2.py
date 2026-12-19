"""A priori item keys; wave-specific casing and the actual native labels are bound by the catalogue."""
from catalog_v2 import conn,variables,labels,tables,csvout,HERE
import json

DEV=('HRS','ELSA','SHARE','MHAS')
INDEX={'HRS':13,'ELSA':6,'SHARE':6,'MHAS':3,'CHARLS':3}
HARM={'HRS':'F12656','ELSA':'F09004','SHARE':'F13222','MHAS':'F12859','CHARLS':'F08915'}
KEY={'HRS':'hhidpn','ELSA':'idauniq','SHARE':'mergeid','MHAS':'unhhidnp','CHARLS':'ID'}
BLOCKS={
 'ces_going':('effort','happy','cannot get going'),
 'ces_enjoy':('effort','happy','enjoyed life'),
 'swls':('close to ideal','excellent conditions','satisfied with life','important things','change almost nothing'),
 'casp_pleasure':('look forward each day','life has meaning','look back with happiness'),
 'casp_realisation':('full of energy','life has opportunities','future looks good'),
 'friends_support':('understanding','can rely on friends','can open up'),
 'cn_affect':('hopeful','fearful','happy'),
 'cn_somatic':('bothered','trouble concentrating','effort','cannot get going')}
COMMON=tuple(list(BLOCKS)[:6])
DOC={'HRS':'https://hrs.isr.umich.edu/sites/default/files/meta/2016/core/qnaire/online/04hr16D.pdf ; https://hrs.isr.umich.edu/sites/default/files/meta/2016/core/codebook/h16lb_r.htm',
 'ELSA':'https://www.elsa-project.ac.uk/study-documentation ; https://www.ucl.ac.uk/population-health-sciences/sites/population_health_sciences/files/elsa_self-comp_questionnaire_w6_0.pdf',
 'SHARE':'https://share-eric.eu/data/data-documentation/questionnaires/wave-6',
 'MHAS':'https://www.mhasweb.org/Documentation/Home.aspx ; https://enasem.org/Resources/DATA/Constructed_Imputed/Created_Variables/MHAS_Created_Variables_Descriptive_Document.pdf',
 'CHARLS':'https://charls.charlsdata.com/pages/Data/2015-charls-wave4/en.html ; https://charls.charlsdata.com/Public/ashelf/public/uploads/document/harmonized_charls/application/Harmonized_CHARLS_D.pdf#page=825'}
def forms():
    out=[]
    def add(d,w,f,b,items,layout,reverse=(),gate=None,mode='interview',route='self'):
        out.append(dict(db=d,w=w,f=f,b=b,items=tuple(items),layout=layout,reverse=tuple(reverse),gate=gate,mode=mode,route=route))
    for w,p,core,lb,life,fri,pres in [(13,'P','F11763','F11779','002','015','014'),(12,'O','F11377','F11393','002','015','014'),(11,'N','F10976','F10992','003','016','015')]:
        for b,k,rev in [('ces_going',[111,113,117],[1]),('ces_enjoy',[111,113,115],[1,2])]:
            add('HRS',w,core,b,[p+'D'+str(j) for j in k],'yes15',rev)
        add('HRS',w,lb,'swls',[p+'LB'+life+k for k in 'ABCDE'],'sw7up',mode='leave-behind',route='returned self-completion')
        add('HRS',w,lb,'friends_support',[p+'LB'+fri+k for k in 'ABC'],'ord4',gate=p+'LB'+pres,mode='leave-behind',route='returned self-completion + any friends=yes')
    for w,f in [(6,'F09171'),(5,'F09165'),(4,'F09158')]:
        for b,k,r in [('ces_going','bdh',[1]),('ces_enjoy','bdf',[1,2])]:
            add('ELSA',w,f,b,['psced'+j for j in k],'yes12',r)
        for b,k,p,l,rev,g in [('swls','abcde','sclife','sw7down',[],None),('casp_pleasure','jkn','scqol','ord4',[0,1,2],None),('casp_realisation','ors','scqol','ord4',[0,1,2],None),('friends_support','abc','scfrd','ord4',[],'scfrd')]:
            add('ELSA',w,f,b,[p+j for j in k],l,rev,g,'self-completion','self-completion; any friend=yes' if g else 'self-completion; positive valid entry')
    for w,f in [(6,'F13386'),(5,'F13352'),(4,'F13319')]:
        for b,k in [('casp_pleasure',[20,21,22]),('casp_realisation',[23,24,25])]:
            add('SHARE',w,f,b,['ac%03d_'%j for j in k],'ord4',[0,1,2])
    add('MHAS',3,'F13055','ces_enjoy',['c49_2_12','c49_4_12','c49_6_12'],'yes12',[1,2])
    add('MHAS',3,'F13055','swls',['d33'+j+'_12' for j in 'abcde'],'sw3down')
    for w in (2,1):add('MHAS',w,'F12859','ces_enjoy',['r'+str(w)+j for j in ('effort','whappy','enlife')],'yes01',[1,2],route='already approved Harmonized C.2; individual observed un-imputed items only; self interview; no new early raw product')
    for w,f in [(3,'F08868'),(2,'F08831'),(1,'F08791')]:
        add('CHARLS',w,f,'ces_going',['dc012','dc016','dc018'],'freq4binary',[1])
        add('CHARLS',w,f,'cn_affect',['dc013','dc014','dc016'],'ord4',[0,2])
        add('CHARLS',w,f,'cn_somatic',['dc009','dc010','dc012','dc018'],'ord4')
    with conn() as c:
        for s in out:
            vs=variables(c,s['f']);look={k.lower():k for k in vs}
            s['items']=tuple(look[k.lower()] for k in s['items'])
            if s['gate']:s['gate']=look[s['gate'].lower()]
    return out

LAYOUT={'yes15':'yes=1/no=5; 8 DK, 9 refusal','yes12':'yes=1/no=2; source-coded DK/RF, nonadministration not NO',
        'yes01':'released recode 1=yes, 0=no; do not use special/imputed values','freq4binary':'1–2 (<3 days)=no, 3–4 (3+ days)=yes; approximate much-of-week threshold',
        'ord4':'integer options 1–4, identical ordered topics across a block; see native labels','sw7up':'1–3 disagree / 4 neutral / 5–7 agree',
        'sw7down':'1–3 agree / 4 neutral / 5–7 disagree','sw3down':'1 agree / 2 neutral / 3 disagree'}
def ncat(s):return 2 if s['layout'] in ('yes15','yes12','yes01','freq4binary') else 3 if s['layout'].startswith('sw') else 4
def metadata():
    spec=forms();dbs=tables(); rows=[];rep=[]
    with conn() as c:
        for s in spec:
            d,w,b,f=s['db'],s['w'],s['b'],s['f']; others=[t['db']+':'+','.join(t['items']) for t in spec if t['b']==b and t['w']==INDEX[t['db']] and t['db']!=d]
            for j,k in enumerate(s['items']):
                t,ls=variables(c,f)[k]; grade='within-source' if b not in COMMON else 'B' if b in ('ces_going','swls') or (d=='SHARE' and b.startswith('casp')) else 'A-items; source-specific reference'
                rows.append(dict(source=d,wave=w,product=dbs[f]['relative_path'],file_id=f,block=b,item=k,meaning=BLOCKS[b][j],native_label=t,
                      native_values=json.dumps(labels(c,f,ls),ensure_ascii=False) or '',harmonisation=LAYOUT[s['layout']],reverse_after_recode=j in s['reverse'],
                      timeframe='past week' if b.startswith(('ces','cn_')) else 'current appraisal; no fixed recall window',mode=s['mode'],route=s['route']+('; gate '+s['gate'] if s['gate'] else ''),
                      missing='whole block/proxy/structural not item omission; unknown codes not scored',other_sources=' | '.join(others),FI_or_disease='no direct dependency; construct correlation possible',grade=grade,source_evidence=DOC[d]))
            if w!=INDEX[d]:rep.append(dict(source=d,baseline_wave=INDEX[d],history_wave=w,block=b,file_id=f,items=';'.join(s['items']),link='same within-source items/options; baseline independent reference applied unchanged',clock='individual interview months; dated earlier only',mode=s['mode'],coverage='see sample_coverage.csv; dictionary count is not a participant count'))
        excluded={
          'CHARLS':{'F08868':('dc011 dc015 dc017','FI: depression, sleep and loneliness; explicit exclusion'), 'F08831':('da056s1 da057_1_','conditional activity frequency; nonparticipation is not item skipping'), 'F08791':('dc028','overall satisfaction single item; cannot stand in for five-item SWLS')},
          'HRS':{'F11763':('PD110 PD112 PD114','FI dependency'),'F11779':('PLB021A PLB022A PLB001A','mastery/constraints or activities, not shared items like MHAS attribution')},
          'ELSA':{'F09171':('PScedA PScedC PScedE scacta scfamg','FI for CES-D listed; activities/contact frequency not friend support')},
          'SHARE':{'F13415':('mh002_ mh003_ mh007_ mh008_ mh009_ mh013_ mh014_ mh015_ mh016_ mh037_','EURO-D month/branching and mixed phrasing; depression/sleep/loneliness FI overlap; no defensible common CES-D triad'),'F13418':('sn014_','network privacy/routing is not perceived friend support')},
          'MHAS':{'F13055':('c49_1_12 c49_3_12 c49_5_12 d25a_12 d25d_12 d25f_12','first three direct FI; control/attribution different from mastery items')}}
        for d,x in excluded.items():
            for f,(kk,why) in x.items():
                vs=variables(c,f)
                for k in kk.split():
                    if k not in vs:continue
                    t,ls=vs[k];rows.append(dict(source=d,file_id=f,product=dbs[f]['relative_path'],wave=dbs[f]['period'],item=k,native_label=t,native_values=json.dumps(labels(c,f,ls),ensure_ascii=False),grade='C',block='reviewed_not_used',FI_or_disease=why,source_evidence=DOC[d]))
        for k in ('dc028','dc042_w3','dc043_w3','dc044_w3','da056s1','da057_1_'):
            f='F08868';t,ls=variables(c,f)[k]
            rows.append(dict(source='CHARLS',wave=3,file_id=f,item=k,native_label=t,grade='C',block='reviewed_not_used',native_values=json.dumps(labels(c,f,ls),ensure_ascii=False),FI_or_disease='domain/overall satisfaction or gated activities: no five-item SWLS, social support or mastery equivalent; health satisfaction also close to self-rated health',source_evidence=DOC['CHARLS']))
        for w,f,keys in [(1,'F12908',['c52b','c52d','c52f']),(2,'F12982',['c49_2','c49_4','c49_6'])]:
            vs=variables(c,f)
            rep.append(dict(source='MHAS',baseline_wave=3,history_wave=w,block='ces_enjoy (original documentation only)',file_id=f,items=';'.join(k+'='+vs[k][0] for k in keys if k in vs),link='historical public-use Harmonized individual item recodes rWeffort/rWwhappy/rWenlife; only that already approved wide file is read',clock='interview year/month in Harmonized',mode='interview',coverage='included in ces_enjoy; not another sample'))
        rep.append(dict(source='MHAS',baseline_wave=3,history_wave='1/2',block='swls',file_id='F12909;F12983;F12859',items='five matching items not verified in searched early labour/control modules or Harmonized W1/W2',link='not substituted with general life satisfaction or luck items',clock='not applicable',mode='not established',coverage='structural/unverified; not scored'))
    return rows,rep
if __name__=='__main__':
    a,b=metadata();csvout(HERE/'COMMON_QUESTIONNAIRE_MAPPING.csv',a);csvout(HERE/'REPEATED_QUESTIONNAIRE_MAPPING.csv',b);print('Dictionary rows',len(a),'repeat block pairs',len(b))
