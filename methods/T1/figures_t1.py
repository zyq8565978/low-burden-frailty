from pathlib import Path
import sys
from public_results import TOP,EQ
sys.path.insert(0,str(TOP/'lqr_fi_manuscript_final/public_plot_runtime'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

def write_figs(out,d):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.savefig(out/(name+'.svg'),bbox_inches='tight',pad_inches=.14)
        fig.savefig(out/(name+'.png'),dpi=320,bbox_inches='tight',pad_inches=.14);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,3.55));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,title,body):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.018',edgecolor='.22',facecolor='white',linewidth=1))
        ax.text(x+w/2,y+h*.71,title,ha='center',va='center',weight='bold',fontsize=10)
        ax.text(x+w/2,y+h*.31,body,ha='center',va='center',fontsize=8.5,linespacing=1.35)
    box(.025,.57,.39,.35,'Existing questionnaires','Current and available past responses\nDemographics and known diseases')
    box(.025,.08,.39,.30,'Eligible respondents','Age ≥50 years; self-report\nAt least two chronic disease groups')
    box(.50,.57,.46,.35,'Model development','18 matched countries and regions\nPooled versus single-country training')
    box(.50,.08,.46,.30,'External evaluation in China','Two item sets; concurrent FI ≥0.20\nEqually weighted item-set AUROC')
    for a,b in [((.42,.74),(.485,.74)),((.22,.39),(.22,.54)),((.73,.55),(.73,.41))]:
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'-|>','color':'.25','lw':1.1})
    save(fig,'Figure1_Study_framework')
    rows={x['layer']:x for x in d['main']};m=rows[EQ]
    fig,(a,b)=plt.subplots(1,2,figsize=(8.8,3.1),gridspec_kw={'width_ratios':[1,1]},layout='constrained')
    for ax,title in [(a,'A   Models trained across countries'),(b,'B   Chinese questionnaire item sets')]:
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11,pad=12);ax.set_xlim(.65,.86);ax.set_xticks([.65,.70,.75,.80,.85]);ax.set_xlabel('AUROC');ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',color='.90',lw=.65);ax.set_axisbelow(True)
    def dot(ax,y,r,k,marker='o',filled=True):
        p,l,u=[float(r[k+e]) for e in ('','_lo','_hi')]
        ax.errorbar(p,y,xerr=[[p-l],[u-p]],fmt=marker,markersize=5.5,color='.10',mfc='.10' if filled else 'white',capsize=3,lw=1.25)
    for y,k in [(2,'pooled'),(1,'best_single'),(0,'mean_single')]:dot(a,y,m,k)
    a.set_yticks([2,1,0],['Pooled','Best single','Single-country\nmean']);a.set_ylim(-.55,2.55)
    for y,k in [(1,'cesd_affect_after_FI'),(0,'cesd_somatic_after_FI')]:
        dot(b,y+.10,rows[k],'pooled');dot(b,y-.10,rows[k],'mean_single','s',False)
    b.set_yticks([1,0],['Affective','Somatic']);b.set_ylim(-.55,1.65)
    b.plot([],[],'o',color='.1',label='Pooled');b.plot([],[],'s',mfc='white',color='.1',label='Single-country mean');b.legend(loc='upper left',frameon=False,fontsize=7.5,ncol=2,columnspacing=.8,handlelength=1)
    save(fig,'Figure2_External_discrimination')
    loc=d['local']
    if loc.get('explanations.csv'):
        v=sorted([r for r in loc['explanations.csv'] if r['level']=='person_calibrated' and r['kind']=='group_signed_sum'],key=lambda x:float(x['mean_abs']))
        if v:
            fig,a=plt.subplots(figsize=(6.7,3.5),layout='constrained');a.barh([r['group'] for r in v],[float(r['mean_abs']) for r in v],color='.32');a.set_xlabel('Mean absolute grouped contribution to frailty probability')
            save(fig,'Figure3_Response_attribution')
    if loc.get('clinical.csv') and loc.get('calibration.csv'):
        fig,(a,b,c)=plt.subplots(1,3,figsize=(10,3.3),layout='constrained')
        for ax,t in zip((a,b,c),('A   Calibration','B   Decision curve','C   Reassessment capacity')):ax.set_title(t,loc='left',fontsize=10,weight='bold')
        a.plot([0,1],[0,1],':',color='.7')
        for i,ls,lbl in [('BD','--','Disease history + demographics'),('BDR','-','With questionnaire responses')]:
            bins=[r for r in loc['calibration.csv'] if r['input']==i and r['status']=='estimated']
            a.plot([float(r['predicted']) for r in bins],[float(r['observed']) for r in bins],ls,marker='o',color='.16',ms=3)
            rr=[r for r in loc['clinical.csv'] if r['type']=='DCA' and r['input']==i];b.plot([float(r['level']) for r in rr],[float(r['net_benefit']) for r in rr],ls,color='.16',label=lbl)
            if i=='BDR' and rr:
                b.plot([float(r['level']) for r in rr],[float(r['assess_all']) for r in rr],':',color='.45',label='Assess all');b.axhline(0,color='.6',lw=.7,label='Assess none')
            rr=[r for r in loc['clinical.csv'] if r['type']=='capacity' and r['input']==i];c.plot([float(r['level']) for r in rr],[float(r['detected_per_1000']) for r in rr],ls,marker='o',color='.12',ms=4)
        a.set(xlabel='Predicted probability',ylabel='Observed fraction');b.set(xlabel='Referral threshold',ylabel='Net benefit');c.set(xlabel='Places per 1,000',ylabel='Detected per 1,000');c.set_xticks([200,300,500]);b.legend(fontsize=6,frameon=False)
        save(fig,'Figure4_Calibration_and_referral')
