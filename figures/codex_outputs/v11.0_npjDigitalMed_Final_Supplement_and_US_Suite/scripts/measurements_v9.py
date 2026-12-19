"""Cohorts, illustrative response encodings and the prespecified endpoint."""
from canvas_v9 import *

def cohorts(c,d):
    c.card('1_1')
    t=c.t
    loc=['United States','England','15 countries','Mexico','China, external']
    for i,((source,n,q),geo) in enumerate(zip(d['ledger'],loc,strict=True)):
        y=13.52+4.89*i
        col=RUST if source=='CHARLS' else INK
        t(15.78,y,f'{source} ({geo})',6.42,False,col,'left',26.4)
        t(61.18,y,f'{n:.1f}k · {q} scales',6.42,True,col,'right',17.9)
        if i!=4:c.h(15.78,61.18,y+2.42,BORDER,.36)
    c.h(15.78,61.18,35.52,LINE,.45)
    c.rect(15.78,37.30,45.4,10.3,WHITE,NAVY,.60,tag='eligibility')
    t(38.48,40.46,f"~{d['approximate_people']:,} adults aged ≥50 years",7.05,True,NAVY)
    t(38.48,44.47,'≥2 of 7 physical chronic conditions',6.42)
    c.v(38.48,47.6,48.85,SLATE,.60)
    c.h(20.0,56.95,48.85,SLATE,.6)
    for x in (20.0,56.95):c.arrow([(x,48.85),(x,53.1)])
    t(38.48,50.96,f"{d['total_form_row_interval'][0]/1000:.1f}k+ questionnaire observations",5.94,False,SLATE,mw=34.85)
    for i,(x,w,col,count,line) in enumerate([(15.45,23.04,NAVY,'22.2k / 5.8k','Train / Calibrate (18 countries)'),
                                              (39.65,21.90,RUST,'3.5k (7.1k rows)','External CHARLS (China)')]):
        c.rect(x,53.32,w,1.,col,tag='count_line_'+str(i))
        t(x+w/2,56.95,count,7.17,True,col,mw=w-.3)
        t(x+w/2,60.88,line,5.67,False,INK,mw=w-.16)

def profiles(c,d):
    c.card('1_2')
    t=c.t
    t(68.14,12.84,'Illustrative response profiles',6.38,True,NAVY,'left',28.)
    t(124.86,12.84,r'FI = deficits / 30 if complete',5.99,False,SLATE,'right',26.6,it=True)
    c.h(68.14,124.86,14.78,LINE,.42)
    for x,lab,mw in [(71.42,'Profile',6.42),(78.33,'Wave',5.81),(109.5,'Omit',5.3),(115.88,'Aberr.',6.),(122.56,'FI',3.76)]:
        t(x,17.42,lab,5.81,True,SLATE,mw=mw)
    t(93.74,16.37,'Item responses',5.7,True,SLATE)
    t(93.74,18.40,'(FI items removed)',5.1,False,SLATE)
    c.h(68.14,124.86,19.96,BORDER,.42)
    # All four rows are explicitly schematic. '_' is one omitted item, and
    # a framed, inset mark represents an anomalous response in the sequence.
    codes=['1111100000','1111110000','1_0X1_00X1','_10X001_1X']
    def cell(x,y,v,size,tag):
        edge=RUST if v=='X' else LINE if v=='_' else NAVY
        c.rect(x-size/2,y-size/2,size,size,NAVY if v=='1' else WHITE,edge if v!='1' else None,
               .60 if v=='X' else .43,tag=tag,z=2)
        if v=='_':c.dot(x,y,.17*size,SLATE)
        if v=='X':c.rect(x-size*.21,y-size*.21,size*.42,size*.42,RUST,z=3)
    for j,vs in enumerate(codes):
        y=[22.03,25.40,29.33,32.70][j]
        t(71.42,y,'A' if j<2 else 'B',6.06,True,NAVY)
        t(78.33,y+.15,r'$t_{-1}$' if j%2==0 else r'$t_0$',5.73)
        for i,v in enumerate(vs):cell(82.85+i*2.42,y,v,2.1,f'profile_{j}_{i}')
        t(109.5,y,f'{vs.count("_")*10}%',5.91)
        t(115.88,y,'Low' if j<2 else 'High',5.91)
        t(122.56,y,['0.11','0.14','0.23','0.31'][j],5.98,j>=2,RUST if j>=2 else INK)
    c.h(68.14,124.86,27.35,BORDER,.38)
    for i,(x,v,lab) in enumerate([(69.35,'0','Low'),(80.07,'1','High'),(91.96,'X','Reversal'),(108.5,'_','Omission')]):
        cell(x,36.07,v,1.45,'profile_key_'+str(i))
        t(x+1.51,36.07,lab,5.48,False,SLATE,'left')
    c.h(68.14,124.86,37.81,LINE,.45)
    t(96.5,39.98,f"Overall response-indicator attribution share (n = {d['overall_n']:,})",6.27,True,INK,mw=56.6)
    t(96.5,42.60,'Mean absolute SHAP · four overseas test cohorts',5.56,False,SLATE,it=True)
    shares=d['shares']
    maximum=max(p for _,p in shares)
    need(len(shares)==7 and abs(sum(p for _,p in shares)-100)<1e-10,'Within-seven share')
    need(abs(sum(round(p,1) for _,p in shares)-100)<1e-9,'Printed sum')
    scale=25.55/maximum
    for i,(name,pct) in enumerate(shares):
        y=45.47+2.69*i
        t(68.14,y,name,5.98,False,INK,'left',21.64)
        bar=c.rect(90.45,y-.716,pct*scale,1.432,NAVY,tag='shap_share_'+str(i))
        t(124.81,y,f'{pct:.1f}%',5.92,True,NAVY,'right')
        need(abs(bar.get_width()/scale-pct)<1e-12,'Source bar geometry')
    c.records['profiles']={'illustrative_only':True,'observed_omission_pct':[10*s.count('_') for s in codes],
        'item_square_side_mm':2.1,'cells':40}
    c.records['shares']={'labels':[r[0] for r in shares],'values_pct':[r[1] for r in shares],
        'printed_pct':[round(p,1) for _,p in shares],'width_per_pct_mm':scale,'total_pct':sum(p for _,p in shares)}

def endpoint(c,d):
    c.card('1_3')
    t=c.t
    t(155,12.93,'Nested predictor specifications (up to 58 features)',6.18,True,NAVY,mw=46.72)
    c.h(131.57,178.43,14.86,LINE,.44)
    xs=[154.38,159.36,164.22,170.,176.47]
    t(131.65,17.03,'Specification',6.,True,SLATE,'left')
    for x,k in zip(xs,['B','D','R','Hist','Cols']):t(x,17.03,k,5.9,True,SLATE)
    c.h(131.57,178.43,19.04,BORDER,.4)
    matrix=[('Demographics only',[1,0,0,0]),('Disease baseline',[1,1,0,0]),('Model I (no diseases)',[1,0,1,1]),('Model II (primary)',[1,1,1,1])]
    totals=[]
    for i,(s,v) in enumerate(matrix):
        y=21.36+3.83*i
        col=NAVY if i==3 else INK
        n=sum(a*b for a,b in zip([4,7,7,40],v))
        t(131.65,y,s,6.05,i==3,col,'left',20.72)
        for x,a in zip(xs[:-1],v):t(x,y,'+' if a else '−',6.86,i==3,col)
        t(xs[-1],y,str(n),6.3,True,col)
        totals.append(n)
    need(totals==[4,11,51,58],'Model dimensions')
    c.records['specifications']=dict(feature_groups=[4,7,7,40],columns=totals)
    c.h(131.57,178.43,35.06,LINE,.45)
    t(155,37.26,'B  Demographics & language (4)     D  Diseases (7)',5.62,False,SLATE,mw=46.4)
    t(155,39.98,'R  Responses (7)     Hist  Prior levels, availability & Δt (40)',5.62,False,SLATE,mw=46.4)
    t(155,43.25,'Hypertension, diabetes, cancer, lung, heart, stroke, arthritis',5.66,False,INK,mw=46.6,it=True)
    c.h(131.57,178.43,45.59,LINE,.45)
    t(155,47.92,'30-item frailty index (≥27 observed deficits)',6.26,True,NAVY,mw=46.7)
    t(155,50.58,'FI = sum of deficits / number observed (27–30)',5.66,False,SLATE,it=True)
    for i,(name,lim) in enumerate([('Low deficit','<0.10'),('Pre-frailty','0.10 to <0.20'),('Frailty','≥0.20, primary target')]):
        y=53.50+2.98*i; col=RUST if i==2 else INK
        t(132.12,y,name,6.17,i==2,col,'left')
        t(177.85,y,lim,6.17,i==2,col,'right')
    t(155,62.17,'Direct FI-overlapping survey items excluded',5.45,False,SLATE,mw=46.1,it=True)

def draw(c,d):
    cohorts(c,d)
    profiles(c,d)
    endpoint(c,d)
