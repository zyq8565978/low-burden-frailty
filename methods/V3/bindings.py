"""Survey identifiers & nonoverlapping original items. Signs orient content, not response quality."""
DBS=['HRS','ELSA','CHARLS','SHARE','LASI','MHAS','KLoSA']
HARM=dict(zip(DBS,['F12656','F09004','F08915','F13222','F12775','F12859','F12669']))
WAVE=dict(zip(DBS,[13,6,3,6,1,3,6]))
NATIVE=dict(zip(DBS,['F11779','F09171','F08868','F13386','F12789','F13055','F12733']))
KEY={'HRS':('hhidpn','hhid'),'ELSA':('idauniq','idahhw6'),'CHARLS':('ID','hhid'),
     'SHARE':('mergeid','hhid6'),'LASI':('prim_key','hhid'),'MHAS':('unhhidnp','h3hhid'),'KLoSA':('pid','hhid')}
def suffix(base,letters,tail=''):return [base+s+tail for s in letters]
def scale(family,items,K,reverse=()):
    assert len(items)>=3 and K>=3 and set(reverse)<=set(items)
    return dict(family=family,items=items,K=K,reverse=list(reverse))
def scales(db):
    if db=='CHARLS':
        return [scale('cesd_affect_after_FI', ['dc013','dc014','dc016'],4,['dc013','dc016']),
                scale('cesd_somatic_after_FI',['dc009','dc010','dc012','dc018'],4)]
    if db=='ELSA':
        def cs(f,s,rev):return scale(f,suffix('scqol',s),4,suffix('scqol',rev))
        return [scale('swls',suffix('sclife','abcde'),7,suffix('sclife','abcde')),scale('cultural_participation',suffix('scact','abcd'),6,suffix('scact','abcd')),
                cs('casp_control','abc','c'),cs('casp_autonomy','efgi','eg'),cs('casp_pleasure','jklmn','jklmn'),
                cs('casp_realisation','opqrs','opqrs')]
    if db=='SHARE':
        return [scale('casp_autonomy',['ac017_','ac018_','ac019_'],4,['ac017_']),
                scale('casp_pleasure',['ac020_','ac021_','ac022_'],4,['ac020_','ac021_','ac022_']),
                scale('casp_realisation',['ac023_','ac024_','ac025_'],4,['ac023_','ac024_','ac025_'])]
    if db=='LASI':return [scale('swls',suffix('fs609','abcde'),7),scale('everyday_discrimination',[f'fs{x}' for x in range(521,527)],6,[f'fs{x}' for x in range(521,527)])]
    if db=='MHAS':
        si=suffix('d33','abcde','_12');a=suffix('d25','abef','_12');b=suffix('d25','cgh','_12')
        return [scale('swls',si,3,si),scale('external_control_luck',a,4,a),scale('responsibility',b,4,b)]
    if db=='HRS':
        si=suffix('PLB002','ABCDE')
        def trait(name,tokens,other=()):
            xs=['PLB031'+v for v in tokens.split()];return scale(name,xs,4,[k for k in xs if k.removeprefix('PLB031') not in other])
        return [scale('swls',si,7),scale('perceived_constraints',suffix('PLB021','ABCDE'),6),
                scale('mastery',suffix('PLB022','ABCDE'),6),scale('religiosity',suffix('PLB027','ABCD'),6),
                scale('neighborhood_disorder',suffix('PLB020','BDFH'),7),
                scale('neighborhood_cohesion',suffix('PLB020','ACEG'),7,suffix('PLB020','ACEG')),
                scale('everyday_discrimination',suffix('PLB029','ABCDE'),6,suffix('PLB029','ABCDE')),
                trait('extraversion','A F J U Z_2'),trait('agreeableness','B G K P Y'),
                trait('neuroticism','D H L Q',('Q',)),trait('conscientiousness','E I N V Z_5',('V',)),
                trait('openness','M O S T W Z_3 Z_4'),
                scale('purpose_in_life',suffix('PLB033','ABCDEFG'),6,suffix('PLB033','BDEF'))]
    return []
def itemmap(db):
    from measurement import ITEMS
    w=WAVE[db];p=f'r{w}';binary='dressa batha eata beda toilta moneya medsa shopa mealsa'.split()
    walk='walksa' if db in ('MHAS','HRS') else 'walk100a'
    mobility=[walk,('clim1a' if db=='LASI' else 'climsa')]+('stoopa lifta dimea armsa'.split())
    disease='shlt hibpe diabe cancre lunge hearte stroke arthre'.split()
    bmi={'HRS':'bmi','SHARE':'bmi'}.get(db,'mbmi')
    sy={'CHARLS':['depresl','flonel','sleeprl'],'LASI':['depresl','flonel',None],'SHARE':['depress',None,'sleep']}.get(db,['depres','flone','sleepr'])
    rec=['imrc8','dlrc8'] if db=='MHAS' else ['imrc','dlrc']
    names=binary+mobility+disease+[bmi]+sy+rec+[None]
    assert len(names)==30
    out={k:[(HARM[db],p+s)] if s else [] for k,s in zip(ITEMS,names)}
    out['date']=[(HARM[db],p+k) for k in ('dy mo yr' if db=='MHAS' else 'dy mo yr dw').split()]
    if db=='MHAS':out['lung']=[(HARM[db],p+'respe')];out['heart']=[(NATIVE[db],'c22a_12')]
    if db=='SHARE':out['lonely']=[('F13415','mh037_')]
    if db=='LASI':out['lung']=[(HARM[db],p+'lunge'),(HARM[db],p+'asthmae')]
    return out
