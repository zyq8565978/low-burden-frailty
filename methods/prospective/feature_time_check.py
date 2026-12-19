"""Pre-outcome audit of measures actually available at baseline in four direct sources."""
from paired_sample import early_china
from overseas_frame import frame,take,HARM,D,pd,cd,HERE,save_csv,band
from charls_frame import by_id
from measurement import reference_role

def audit(db):
    cd.isolate();R={};origin={}
    if db=='CHARLS':
        inc,b,raw,dis=early_china(baseline_only=True);dis.columns=D;hh=b.hhid
        inc&=inc.index.isin(set().union(*(a.index for a in raw.values())))
        sex=by_id('F08831',['xrgender']).xrgender;edu=by_id('F08826',['zbd001','bd001','bd001_w2_1','bd001_w2_3','bd001_w2_4'])
        old=edu.zbd001.where(edu.bd001_w2_1.eq(1)).combine_first(edu.bd001_w2_3.where(edu.bd001_w2_1.eq(2)))
        v=edu.bd001_w2_4.where(edu.bd001_w2_4.between(1,11)).combine_first(old.where(edu.bd001_w2_4.eq(12)))
        v=v.combine_first(edu.bd001.where(edu.bd001.between(1,11)))
        R.update(age=b.r2agey,sex=sex.where(sex.isin([1,2])),education_record=v.where(v.between(1,11)),language=pd.Series(dtype=float))
        origin.update(age='2013 r2agey',sex='2013 native xrgender',education_record='2013 native BD001 and previous/current confirmation route; no later waves',language='individual language not recorded in frozen questionnaire')
    else:
        q=frame(db,baseline_only=True);inc=q['inc'];b=q['base'];dis=q['dis'];hh=b[q['hh']];age={'HRS':'r11agey_b','ELSA':'r5agey','SHARE':'r5agey'}[db];R['age']=b[age];origin['age']=age
        if db=='HRS':
            pre=take(db,'F11001',['NX060_R','NZ216']);a=take(db,'F10973',['NA012']);ed=take(db,'F10974',['NB014','NB015','NB016','NB017M'])
            R['sex']=pre.NX060_R.where(pre.NX060_R.isin([1,2]));R['language']=a.NA012.where(a.NA012.isin([1,2]));grades=ed.NB014.where(ed.NB014.between(0,17)).combine_first(pre.NZ216.where(pre.NZ216.between(0,17)))
            R['education_record']=grades;R['direct_degree_response']=ed.NB017M.where(ed.NB017M.isin([1,2,3,7]))
            origin.update(sex='2012 refreshed respondent preload NX060_R',language='2012 interview NA012',education_record='2012 NB014 or 2012 preload NZ216 completed grade; NOT identical to the frozen degree classification',direct_degree_response='2012 NB017M as recorded; not asked of most returning respondents; never reuse a 2016 answer')
        if db=='ELSA':
            a=take(db,'F09165',['indsex']);e=take(db,'F09167',['edqual']);R['sex']=a.indsex.where(a.indsex.isin([1,2]));R['language']=pd.Series(dtype=float);R['education_record']=e.edqual.where(e.edqual.between(1,7));origin.update(sex='W5 indsex',education_record='W5 derived qualification edqual (current and prior waves only); foreign/other requires mapping',language='individual language not recorded in frozen questionnaire')
        if db=='SHARE':
            a=take(db,'F13359',['gender']);e=take(db,'F13372',['isced1997_r']);l=take(db,HARM[db],['r5lang_s']);valid_codes={int(k) for k in cd.vl(HARM[db],'r5lang_s') if k.isdigit() and int(k)>0}
            R['sex']=a.gender.where(a.gender.isin([1,2]));R['education_record']=e.isced1997_r.where(e.isced1997_r.between(0,6));R['language']=l.r5lang_s.where(l.r5lang_s.isin(valid_codes));origin.update(sex='W5 cv_r observed gender',education_record='W5 ISCED-97 respondent 0-6; other or still at school not relabelled',language='W5 observed interview language in codebook; not inferred from country')
    hh=cd.idstr(hh);validhh=hh.notna()&~hh.str.fullmatch(r'|-[0-9]+',na=False)
    if (inc&~validhh).any():raise ValueError('Missing baseline household')
    sel=inc.index[inc & ~reference_role(db+':'+hh)];out=[]
    for k in D:
        R[k]=dis[k].where(dis[k].isin([0,1]));origin[k]={'HRS':'2012 native C module as-of','ELSA':'W5 as-of diagnosis with dispute flags','SHARE':'W5 as-of harmonized ever diagnosis','CHARLS':'2013 native new/reinterview and as-of harmonized flags'}[db]
    for k,x in R.items():out.append(dict(source=db,feature=k,role='t0 predictor coverage audit',origin=origin[k],eligible_nonreference=band(len(sel)),observed=band(x.reindex(sel).notna().sum()),missing=band(x.reindex(sel).isna().sum())))
    return out

if __name__=='__main__':
    import sys
    for db in sys.argv[1:]:
        if db not in ('CHARLS','HRS','ELSA','SHARE'):raise ValueError('Unsupported entry')
        rows=audit(db);save_csv(HERE/(db+'_t0_predictor_clock.csv'),rows);print(db,'real dated baseline demographic and disease coverage saved',flush=True)
