"""Population-level representation, TabPFN and valuation. Schematic prompts only."""
from canvas_v9 import *

def encoding(c,d):
    c.card('2_1')
    t=c.t
    t(38.5,78.93,'Label-free household reference calibration',6.32,True,NAVY,mw=46.)
    c.rect(15.48,83.99,16.72,12.23,WHITE,SLATE,.60,tag='raw_items')
    t(23.84,86.45,'Raw item vector',6.04,True,mw=15.4)
    c.h(16.40,31.28,88.42,BORDER,.4)
    t(23.84,90.53,'Structural skip',5.75,False,SLATE)
    t(23.84,93.98,'Item omission',5.75,False,SLATE)
    for i,(y,col,title,detail) in enumerate([(81.54,NAVY,'7 current LQR metrics','GRM / IRT fit & order errors'),
                    (90.97,RUST,'Prior-wave history','Prior level, availability & Δt')]):
        c.rect(36.25,y,23.0,7.74,WHITE,col,.62,tag='current_history_'+str(i))
        t(47.75,y+2.25,title,5.98,True,INK,mw=21.8)
        t(47.75,y+5.45,detail,5.51,False,SLATE,mw=21.77)
    c.h(32.2,34.02,90.105,SLATE,.60)
    c.v(34.02,85.41,94.84,SLATE,.60)
    for y in (85.41,94.84):
        c.arrow([(34.02,y),(36.06,y)],NAVY)
        c.h(59.25,61.21,y,SLATE,.6)
    c.v(61.21,85.41,104.23,SLATE,.6)
    c.arrow([(61.21,104.23),(59.45,104.23)],SLATE)
    c.rect(15.48,100.49,43.77,7.48,WHITE,NAVY,.62,tag='encoded_form')
    t(37.365,102.73,r'Form representation  $x_{i,q}$',6.18,True,NAVY,mw=42.)
    t(37.365,105.91,'Adults without prior records remain eligible',5.57,False,SLATE,mw=42.)
    c.h(15.48,61.48,109.63,LINE,.45)
    t(38.5,111.82,r'Equal form weights · two intercepts ($\alpha_1=0$)',5.92,True,INK,mw=45.44)
    t(38.5,116.56,r'$\bar{p}_{i,c} = \frac{1}{|Q_i|}\sum_{q\in Q_i} P_{\theta}(y=c\mid x_{i,q},\mathcal{D}_{\mathrm{ctx}})$',
      8.15,False,NAVY,mw=45.56,mh=5.65,tag='form_mean')
    t(38.5,123.68,r'$\widetilde{p}_{i,c} = \frac{\exp(\log\bar{p}_{i,c}+\alpha_c)}{\sum_{k=1}^{3}\exp(\log\bar{p}_{i,k}+\alpha_k)}$',
      7.96,False,NAVY,mw=45.56,mh=7.24,tag='calibration')

def transformer(c,d):
    c.card('2_2')
    t=c.t
    t(96.5,78.96,'Single-country models',6.34,True,INK)
    t(96.5,82.06,'Small local samples and language-specific scales can limit transfer.',5.96,False,SLATE,mw=56.96)
    c.h(68.17,124.83,84.20,LINE,.45)
    t(96.5,86.59,'In-context tabular attention · 32 ensemble members',6.43,True,NAVY,mw=56.92)
    t(78.56,90.15,r'18-country context $(X,y)$',5.79,True,INK,mw=21.25)
    t(107.92,90.15,'Feature and class permutations',6.,True,INK,mw=33.1)
    # The two orthogonal directions use independent attention links.
    x0=70.43;y0=94.03;step=2.79;side=2.52
    c.arrow([(x0,92.48),(x0+step*5+side,92.48)],NAVY,both=True)
    c.arrow([(68.94,y0),(68.94,107.98)],NAVY,both=True)
    cells=['132010','201312','310201','023112','20130?']
    fills=[WHITE,FAINT,MED,NAVY]
    for j,row in enumerate(cells):
        y=y0+step*j+(1.02 if j==4 else 0)
        for k,v in enumerate(row):
            x=x0+k*step
            q=v=='?'
            c.rect(x,y,side,side,WHITE if q else fills[int(v)],RUST if q else MED,.65 if q else .33,
                   tag='target_cell' if q else f'prompt_{j}_{k}')
            if q:t(x+side/2,y+side/2+.222,'?',5.48,True,RUST,mh=2.02,tag='unknown')
    c.h(x0,x0+step*5+side,105.55,NAVY,.41,ls=(0,(2.1,1.6)))
    t(78.57,110.94,r'Target query $(x_q,\ ?)$',5.88,True,INK,mw=21.15)
    c.arrow([(87.48,100.59),(90.21,100.59)],NAVY)
    tags=['1','2','3','4','…','32']
    for j,v in enumerate(tags):
        x=90.95+5.81*j
        if v=='…':
            t(x+2.49,94.27,'···',7.21,True,NAVY)
        else:
            c.rect(x,92.42,5.0,3.70,WHITE,NAVY,.6,tag='member_'+v)
            t(x+2.50,94.27,'['+v+']',5.87,True,NAVY,mw=4.41)
    t(107.99,100.04,r'$P(y_q=c\mid x_q,\mathcal{D}_{\mathrm{ctx}})=$',7.28,False,NAVY,mw=33.46,tag='ensemble_lhs')
    t(107.99,105.18,r'$\operatorname{softmax}_{c}\!\left(\frac{1}{32}\sum_{m=1}^{32}\frac{z_m(\pi_m(\mathcal{D}_{\mathrm{ctx}},x_q))}{T}\right)$',
      7.31,False,NAVY,mw=33.68,mh=6.44,tag='ensemble_logits')
    t(107.99,110.94,'TabPFN v2 · Model II',5.99,True,INK)
    c.h(68.17,124.83,113.03,LINE,.45)
    for j,txt in enumerate(['Frozen synthetic-prior weights, single pass without fine-tuning.',
                 'Up to 3,000 context records across 18 countries (T = 0.8, seed 13).',
                 'Paired 1,000-draw household bootstrap with fixed trained fits.']):
        y=115.90+4.45*j
        c.rect(68.38,y-.55,1.1,1.1,NAVY,tag='method_lock_'+str(j))
        t(70.73,y,txt,5.86,False,INK,'left',54.43)
    c.records['transformer']={'main_model_members':32,'displayed_step_labels':tags,'attention_axes':2,
                               'schematic_prompt':[5,6],'feature_and_class_permutations':True,'target_cell':[4,5]}

def game(c,d):
    c.card('2_3')
    t=c.t
    t(155,78.95,'15 non-empty coalitions across 4 development cohorts',6.12,True,NAVY,mw=46.84)
    t(155,84.23,r'$\phi_k(v) = \sum_{S\subseteq\mathcal{N}\setminus\{k\}}\frac{|S|!(4-|S|-1)!}{4!}\,[v(S\cup\{k\})-v(S)]$',
      6.86,False,INK,mw=46.88,mh=5.72,tag='shapley_definition')
    t(155,89.22,r'$v(S) = \mathrm{AUROC}_{\mathrm{Model\ II}}(S)-\mathrm{AUROC}_{\mathrm{Disease}}(S)$',
      6.64,False,INK,mw=46.52,mh=2.95,tag='game_value')
    t(155,92.72,r'${\sum}_{k=1}^{4}\phi_k = +0.047$',6.84,False,NAVY,mw=38,mh=3.77,tag='additive_total')
    c.h(131.62,178.38,95.20,LINE,.44)
    # Use only the tabulated external AUROCs. No curve smoothing or extrapolation.
    for x,col,txt,dash in [(131.54,RUST,'Pilot-guided allocation','-'),(153.55,NAVY,'Matched-budget random',(0,(2.7,1.65)))]:
        c.h(x,x+3.14,97.45,col,.88,ls=dash)
        t(x+3.84,97.45,txt,5.42,False,INK,'left',18.04 if x<140 else 21.35)
    vals=np.asarray(d['budgets'])
    b=vals[:,0]; chosen=d['budget_selection']['development_nominated_pct']
    j=list(b).index(chosen)
    delta=d['budget_selection']['guided_minus_random_at_40'][0]
    t(155,100.52,rf'$b^*={chosen}\%$    {vals[j,1]:.3f} vs {vals[j,2]:.3f},  Δ = {delta:+.3f}',5.98,True,INK,mw=46.92)
    x0,x1=141.76,178.13;y0,y1=103.4,118.91
    fx=lambda a:x0+1.43+(x1-x0-2.52)*(a-20)/80
    fy=lambda a:y1-(y1-y0)*(a-.788)/(.822-.788)
    c.line([(x0,y0),(x0,y1),(x1,y1)],SLATE,.55,tag='open_auroc_axis')
    for p in [.79,.80,.81,.82]:
        y=fy(p)
        c.h(x0-.69,x0,y,SLATE,.46)
        t(x0-1.31,y,f'{p:.2f}',5.30,False,SLATE,'right')
    t(132.38,111.13,'External AUROC',5.62,True,SLATE,rot=90,mh=15.43)
    for budget in b:
        c.v(fx(budget),y1,y1+.58,SLATE,.44)
        t(fx(budget),120.92,str(int(budget))+'%',5.23,False,SLATE)
    c.v(fx(chosen),fy(vals[j,1]),y1,LINE,.6,ls=(0,(2.4,1.7)),tag='chosen_budget')
    errors=[]
    for k,name,col,sty in [(2,'random',NAVY,(0,(3.4,1.6))),(1,'guided',RUST,'-')]:
        pts=list(zip(fx(b),fy(vals[:,k])))
        l=c.line(pts,col,.92,ls=sty,tag='budget_'+name,z=3.2)
        for i,(x,y) in enumerate(pts):
            if k==1 and i==j:c.dot(x,y,.76,INK,WHITE,.42,tag='development_choice',z=6)
            elif k==1:c.dot(x,y,.475,RUST,WHITE,.32,z=5)
            else:c.rect(x-.425,y-.425,.85,.85,WHITE,NAVY,.52,z=4)
        arr=l.get_xydata()
        back=np.c_[(arr[:,0]-x0-1.43)*80/(x1-x0-2.52)+20,.788+(y1-arr[:,1])*.034/(y1-y0)]
        errors.append(float(np.max(abs(back-vals[:,[0,k]]))))
    need(max(errors)<1e-12,'Budget coordinate check')
    t(159.38,123.49,'Training label budget (20%–100%)',5.68,True,INK,mw=37.43)
    t(155,126.09,'Development-selected budget · 60% fewer training labels.',5.47,False,SLATE,mw=47.,it=True)
    c.records['curves']={'source':'C_budget.csv','coordinates':d['budgets'],'max_data_error':max(errors),
         'selected_budget_pct':chosen,'guided_minus_random':delta,'open_axes':True}

def draw(c,d):
    encoding(c,d)
    transformer(c,d)
    game(c,d)
