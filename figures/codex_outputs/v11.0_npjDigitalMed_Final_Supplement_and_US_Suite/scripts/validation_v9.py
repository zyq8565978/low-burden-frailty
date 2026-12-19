"""Paired validation comparisons and the development-to-evaluation score flow."""
from canvas_v9 import *
from decimal import Decimal,ROUND_HALF_UP

def fmt(x,sign=False):
    r=Decimal(str(x)).quantize(Decimal('0.001'),rounding=ROUND_HALF_UP)
    return ('+' if sign and r>0 else '')+str(r).replace('-','−')

def timeline(c,d):
    c.card('3_1');t=c.t
    t(50,142.81,'18 development countries · Paired multi-wave cohorts (CHARLS n ≈ 2.0k)',6.16,True,NAVY,mw=69.)
    xs=[26.12,49.79,73.8]
    anchors=[(r'$t_{-1}$','Earlier wave','23–49 months prior'),(r'$t_0$','Index wave','Concurrent LQR & diseases'),
             (r'$t_0\,/\,t_{+1}$','Frailty outcome','30-item frailty index')]
    for i,(x,(lab,note,a)) in enumerate(zip(xs,anchors)):
        t(x,146.32,lab,6.97,False,NAVY,mh=2.66)
        c.dot(x,149.27,.90,WHITE if i==2 else NAVY,NAVY,.68,tag=f'wave_{i}')
        if i<2:c.arrow([(x+1.02,149.27),(xs[i+1]-1.25,149.27)],NAVY)
        t(x,152.37,note,6.14,True,INK)
        t(x,155.32,a,5.67,False,SLATE,mw=[20.7,24.6,20.86][i])
    c.h(15.55,84.45,157.53,LINE,.45)
    z=d['comparisons']
    international,local=z['international_local_delta_and_limits'][:2]
    rows=[('18 countries vs single country','Cross-national pooling gain',fmt(z['pool_minus_single_country_mean'][0],True)+' AUROC'),
          ('Model II vs disease baseline','Incremental response value',fmt(d['valuation']['external_gain'][0],True)+' AUROC'),
          ('Zero-shot vs 10% local labels','External AUROC comparison',fmt(international)+' vs '+fmt(local)),
          ('Earlier wave (2013 → 2015)','2-year longitudinal signal',fmt(z['earlier_auc'][0])+', '+fmt(z['earlier_gain'][0],True))]
    for i,(a,b,n) in enumerate(rows):
        y=161.00+5.98*i
        t(15.67,y,a,5.88,False,INK,'left',24.38)
        c.arrow([(40.96,y),(43.69,y)],NAVY)
        t(44.68,y,b,5.84,False,INK,'left',24.64)
        t(84.19,y,n,5.99,True,RUST if i==2 else NAVY,'right',13.80)
        if i<3:c.h(15.67,84.21,y+2.98,BORDER,.39)
    c.records['comparisons']=[list(row) for row in rows]

def scoring(c,d):
    c.card('3_2');t=c.t
    steps=[(91.19,108.52,r'Form scores $p_{i,q}$'),(111.71,129.56,r'Person mean $\bar{p}_i$'),
           (132.75,153.67,r'Calibrated risk $\widetilde{p}_i$'),(156.86,178.32,'Priority triage')]
    for i,(a,b,lab) in enumerate(steps):
        c.rect(a,142.53,b-a,5.88,WHITE,INK,.65,tag=f'score_box_{i}')
        t((a+b)/2,145.47,lab,6.06,True,NAVY,mw=b-a-1.02,mh=3.46)
        if i<3:c.arrow([(b+.18,145.47),(steps[i+1][0]-.24,145.47)],SLATE)
    for i,(x,x1,y,txt,goal,detail) in enumerate([(91.19,114.27,152.33,'Dev. calibration (5.8k)',143.21,r'2 intercepts $(\alpha)$'),
        (119.33,151.57,157.58,'Dev. miss targets (5%–25%)',167.59,r'Threshold $\tau$')]):
        c.rect(x,y-2.17,x1-x,4.34,WHITE,SLATE,.65,tag=f'development_branch_{i}')
        t((x+x1)/2,y,txt,5.93,False,INK,mw=x1-x-1.45)
        c.arrow([(x1+.04,y),(goal,y),(goal,148.67)],NAVY)
        t((x1+goal)/2,y-1.67,detail,5.80,False,NAVY,mw=goal-x1-1.15)
    c.h(91.19,178.32,161.10,LINE,.44)
    t(91.35,163.61,'Multi-cohort evaluation domains',6.26,True,NAVY,'left',41.46)
    t(138.35,163.61,'Three-state clinical prioritisation',6.26,True,NAVY,'left',39.82)
    left=['Subgroup equity across 43 age, sex & education strata',
          'Multi-cohort risk calibration across 35 probability bins',
          'Standardized net benefit across clinical risk thresholds',
          'Fixed reassessment quotas (200–500 per 1,000 adults)']
    for j,txt in enumerate(left):
        t(91.35,167.64+j*4.38,txt,5.50,False,INK,'left',41.78)
    ys=[168.08,174.35,180.62]
    c.v(134.92,ys[0],ys[-1],NAVY,.6)
    c.h(133.62,134.92,ys[1],NAVY,.6)
    for i,(y,txt) in enumerate(zip(ys,['Low deficit (<0.10) · routine surveillance',
                       'Pre-frailty (0.10–<0.20) · preventive monitoring',
                       'Frailty (≥0.20) · priority comprehensive assessment'])):
        c.arrow([(134.92,y),(137.18,y)],NAVY)
        x=138.94
        if i==0:c.dot(x,y,.63,NAVY,tag='low_state')
        if i==1:c.rect(x-.62,y-.62,1.24,1.24,NAVY,tag='pre_state')
        if i==2:c.polygon([(x-.82,y+.58),(x+.82,y+.58),(x,y-.84)],RUST,tag='frail_state')
        t(140.58,y,txt,5.52,i==2,RUST if i==2 else INK,'left',37.94)
    c.records['triage']=dict(scoring_boxes=4,development_inputs=2,domains=4,branches=3,
                              interpretation='Illustrative clinical pathways, not measured treatment effects.')

def draw(c,d):
    timeline(c,d);scoring(c,d)
