"""Figure 3, locked Style 1. Render one palette at a time through the v8 builder."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common_v8 import *
import fig3_data

STEM='Figure_3'
DIVIDER='#CBD5E1'

def _axis(fig,name,x,xend,y,yend,limits,ticks,title):
    ax=box(fig,x,y,xend-x,yend-y)
    ax.set_gid(name)
    ax.set(xlim=limits,ylim=(yend,y))
    ax.set_xticks(ticks,[f'{t:.2f}' for t in ticks])
    ax.set_yticks([])
    ax.set_facecolor(WHITE)
    ax.grid(False)
    for edge in ['left','bottom']:
        ax.spines[edge].set_linewidth(.55)
        ax.spines[edge].set_color(INK)
    ax.tick_params(axis='both',direction='out',width=.5,length=2.2,pad=2.15,labelsize=6.2,color=INK)
    ax.set_xlabel(title,labelpad=2.8,fontsize=6.9)
    return ax

def _point(ax,key,value,y,c,marker='o',filled=False,ci=False,ms=3.85):
    x=float(value[0])
    if ci:
        lo,hi=value[1:]
        require(ax.get_xlim()[0]<lo<=x<=hi<ax.get_xlim()[1],key+' CI fits axis')
        line,=ax.plot([lo,hi],[y,y],c=c,lw=.85,solid_capstyle='round',zorder=2.8)
        line.set_gid(key+'_ci')
        require(np.array_equal(line.get_xdata(),[lo,hi]) and np.array_equal(line.get_ydata(),[y,y]),key+' interval coordinates')
    artist,=ax.plot(x,y,ls='none',marker=marker,ms=ms,mfc=c if filled else WHITE,
                    mec=WHITE if filled else c,mew=.43 if filled else .85,zorder=3.5)
    artist.set_gid(key)
    artist.set_color(c)
    require(artist.get_xdata()[0]==x and artist.get_ydata()[0]==y
            and ax.get_xlim()[0]<x<ax.get_xlim()[1],key+' marker coordinates')

def _connect(ax,x1,x2,y,color=LINK,lw=.9,ls='-'):
    line,=ax.plot([x1,x2],[y,y],color=color,lw=lw,ls=ls,solid_capstyle='round',zorder=1.8)
    require(np.array_equal(line.get_xdata(),[x1,x2]),'Paired link coordinates')

def _rule(fig,letter,label,value,y):
    # Left- and right-aligned anchors make these exact edges independent of
    # font metrics and of renderer resolution. Verify the actual text boxes.
    require(label.get_ha()=='left' and value.get_ha()=='right','Rule anchor alignment')
    renderer=fig.canvas.get_renderer()
    limits=np.array([label.get_window_extent(renderer).x0,value.get_window_extent(renderer).x1])
    ends=limits/fig.bbox.width
    line=mpl.lines.Line2D(ends,[1-y/fig.hh]*2,lw=.45,color=DIVIDER,
                          transform=fig.transFigure,solid_capstyle='butt',zorder=4)
    line.set_gid('rule_'+letter)
    fig.add_artist(line)
    measured=line.get_transform().transform(line.get_xydata())[:,0]
    delta=float(np.max(np.abs(measured-limits))*fig.ww/fig.bbox.width)
    expected={'a':[2.45,79.65],'b':[84.4,180.7]}[letter]
    check(delta<1e-12 and np.allclose(ends*fig.ww,expected,atol=1e-12,rtol=0)
          and line.get_solid_capstyle()=='butt' and line.get_linewidth()==.45
          and line.get_color()==DIVIDER and 0<ends[0]<ends[1]<1,
          'Figure 3'+letter+' separator spans its label and value text bounds')
    fig.rule_checks[letter]=dict(row=label.get_text(),ends_mm=ends*fig.ww,top_mm=y,
        max_edge_error_mm=delta,colour=line.get_color(),width_pt=line.get_linewidth())

def _legend(fig,x,y,label,color=HERO,marker='o',solid=False,size=6.2):
    fig.add_artist(mpl.lines.Line2D([x/fig.ww],[1-y/fig.hh],transform=fig.transFigure,
                   color=color,ms=3.35 if solid else 3.08,mfc=color if solid else WHITE,marker=marker,
                   mec=color,mew=.45 if solid else .8,ls='none'))
    toptext(fig,x+1.7,y,label,size,color=INK)

def _countries(fig,d):
    heading(fig,2.2,3.1,'a','Cross-national scaling across 18 training populations')
    _legend(fig,5.15,9.4,'Model I',BASELINE)
    _legend(fig,22.35,9.4,'Model II (95% CI)',solid=True)
    gain=d['pooled_minus_country_mean'][1][0]
    pooled=d['countries'][-1]['model_II'][0]
    toptext(fig,49.3,9.4,'Pooled gain: '+num(gain,True),6.25,True,color=INK)
    fig.add_artist(mpl.lines.Line2D([44.2/183,48.0/183],[1-9.4/136]*2,lw=.65,ls=(0,(3.,2.8)),
                 color=HERO,transform=fig.transFigure))
    ax=_axis(fig,'cross_national',24.1,71.2,13.8,126.5,(.530,.854),np.arange(55,86,5)/100,'CHARLS AUROC')
    ax.axvline(pooled,lw=.65,c=HERO,ls=(0,(3.,2.8)),zorder=1)
    ys=np.arange(20)*5.52+16.60
    ys[-2:]+=2.15
    for i,(row,y) in enumerate(zip(d['countries'],ys,strict=True),1):
        mark='D' if i==20 else 'o'
        a,b=row['model_I'],row['model_II']
        label=toptext(fig,2.45,y,row['population'],6.5,i==20)
        value=toptext(fig,79.65,y,num(b[0]),6.5,i==20,ha='right')
        if row['population']=='Single-country mean':
            _rule(fig,'a',label,value,(ys[-3]+ys[-2])/2)
        _connect(ax,a[0],b[0],y)
        _point(ax,f'train_{i}_model_1',a,y,BASELINE,mark,False,False,3.7 if i<20 else 4.)
        _point(ax,f'train_{i}_model_2',b,y,HERO,mark,True,True,4.25 if i<20 else 4.65)
    check(len(d['countries'])==20 and all(v['model_II'][0]>=w['model_II'][0]
          for v,w in zip(d['countries'][:17],d['countries'][1:18])) and pooled==.817 and gain==.078,
          'Style 1a: 18 countries in decreasing order, two summaries, 40 points and 20 full-model intervals')
    return ax

def _algorithms(fig,d):
    heading(fig,84.1,3.1,'b','Algorithm benchmark and zero-shot comparison in China')
    _legend(fig,85.45,9.4,'Model I',BASELINE)
    _legend(fig,98.75,9.4,'Model II (95% CI)',solid=True)
    _legend(fig,123.4,9.4,'18-country zero-shot',solid=True)
    _legend(fig,150.65,9.4,'10% local Chinese training',ACCENT,'s')
    ax=_axis(fig,'algorithms_and_local',100.8,167.6,13.8,65.3,(.70,.85),[.70,.73,.76,.79,.82,.85],'CHARLS AUROC')
    upper=[17.38+i*7.1 for i in range(4)]
    lower=[47.1+i*7.1 for i in range(3)]
    for i,(r,y) in enumerate(zip(d['algorithms'],upper,strict=True),1):
        toptext(fig,84.4,y,r['algorithm'],6.5)
        a,b=r['model_I'],r['model_II']
        _connect(ax,a[0],b[0],y)
        _point(ax,f'algorithm_{i}_model_1',a,y,BASELINE,ci=True,ms=3.75)
        _point(ax,f'algorithm_{i}_model_2',b,y,HERO,filled=True,ci=True,ms=4.25)
    by_name={r['unit']:r for r in d['local10']}
    order=['Somatic items','Person-level','Affective items']
    for i,(name,y) in enumerate(zip(order,lower,strict=True),1):
        r=by_name[name]
        a,b=r['international'],r['local']
        label=toptext(fig,84.4,y,name,6.5)
        _connect(ax,a,b,y)
        _point(ax,f'local_{i}_international',[a],y,HERO,filled=True,ms=4.25)
        _point(ax,f'local_{i}_domestic',[b],y,ACCENT,'s',ms=3.45)
        value=toptext(fig,180.7,y,'Δ = '+num(r['local_minus_international'][0],True),6.3,ha='right')
        if name=='Somatic items':
            _rule(fig,'b',label,value,(upper[-1]+lower[0])/2)
    check([num(by_name[name]['local_minus_international'][0],True) for name in order]==['+0.008','+0.005','−0.010'],
          'Style 1b: 8 algorithm intervals and 3 local-minus-international comparisons at released precision')
    return ax

def _china(fig,d):
    heading(fig,84.1,78.9,'c','CHARLS 2-year earlier wave (2013→2015)',size=6.5)
    _legend(fig,85.2,85.5,'2013 baseline',BASELINE,size=5.65)
    _legend(fig,100.25,85.5,'2013 Model II',solid=True,size=5.65)
    _legend(fig,116.0,85.5,'2015 concurrent',ACCENT,'D',size=5.65)
    ax=_axis(fig,'china_earlier',97.55,122.2,90.2,126.5,(.69,.83),[.70,.74,.78,.82],'AUROC')
    rows={r['label']:r for r in d['China']}
    order=['Somatic items','Person-level','Equal-weight','Affective items']
    for i,name in enumerate(order):
        r=rows[name]
        y=94.7+9.05*i
        a,b,c=r['baseline'],r['model_II'],r['concurrent']
        toptext(fig,84.35,y,name.replace(' items',''),6.2)
        _connect(ax,a[0],b[0],y,LINK,1.)
        _connect(ax,b[0],c[0],y,LINK,.78,(0,(1.2,1.5)))
        _point(ax,f'charls_{i+1}_1',a,y,BASELINE,ms=3.55)
        _point(ax,f'charls_{i+1}_2',b,y,HERO,filled=True,ms=4.15)
        _point(ax,f'charls_{i+1}_3',c,y,ACCENT,'D',ms=3.55)
        toptext(fig,130.0,y,num(r['early_gain'][0],True),6.2,ha='right')
    check([num(rows[n]['early_gain'][0],True) for n in order]==['+0.044','+0.037','+0.035','+0.026'],
          'Style 1c: 12 time anchors with paired early gains by analysis level')
    return ax

def _overseas(fig,d):
    heading(fig,134.4,78.9,'d','Overseas earlier wave (23–49 mo)',size=6.5)
    _legend(fig,136.0,85.5,'Baseline',BASELINE,size=5.9)
    _legend(fig,152.2,85.5,'Model II (95% CI)',solid=True,size=5.9)
    ax=_axis(fig,'overseas_earlier',149.65,172.65,90.2,126.5,(.63,.90),[.65,.73,.81,.89],'AUROC')
    rows={r['label']:r for r in d['overseas_test']}
    order=['ELSA','SHARE','HRS','MHAS']
    for i,name in enumerate(order):
        r=rows[name]
        y=94.7+9.05*i
        a,b=r['baseline'],r['model_II']
        toptext(fig,134.65,y,f"{name} · {r['months']}m",6.2)
        _connect(ax,a[0],b[0],y)
        _point(ax,f'overseas_{i+1}_model_2',b,y,HERO,filled=True,ci=True,ms=3.9)
        _point(ax,f'overseas_{i+1}_baseline',a,y,BASELINE,ms=3.35)
        toptext(fig,180.7,y,num(r['early_gain'][0],True),6.2,ha='right')
    check([num(rows[n]['early_gain'][0],True) for n in order]==['+0.030','+0.020','+0.025','+0.032'],
          'Style 1d: four paired overseas points and exact marginal full-model 95% intervals')
    return ax

def build():
    info=fig3_data.load()
    fig=chart(136.)
    fig.rule_checks={}
    axes=[draw(fig,info) for draw in (_countries,_algorithms,_china,_overseas)]
    points=[line for a in axes for line in a.lines if line.get_gid() and not line.get_gid().endswith('_ci')]
    intervals=[line for a in axes for line in a.lines if line.get_gid() and line.get_gid().endswith('_ci')]
    check(len(points)==74 and len(intervals)==32 and len(set(l.get_gid() for l in points+intervals))==106,
          'Style 1: 74 distinct markers and 32 exact horizontal CI paths')
    check(all(not a.patches and not a.spines['right'].get_visible() and not a.spines['top'].get_visible()
              and not any(t.get_visible() for t in a.get_xgridlines()+a.get_ygridlines()) for a in axes),
          'Style 1: no row fills, no grids, open axes')
    require(set(fig.rule_checks)=={'a','b'},'Both horizontal separators present')
    check(all(p.get_markerfacecolor()==HERO if p.get_markeredgecolor()==WHITE
              else (p.get_markerfacecolor()==WHITE and p.get_markeredgecolor() in (BASELINE,ACCENT))
              for p in points),'Solid primary and open comparator symbols')
    check(all(l.get_color()==(BASELINE if '_model_1_ci' in l.get_gid() else HERO)
              for l in intervals),'Interval colours match their estimators')
    info.update(separators=fig.rule_checks,marker_count=len(points),whisker_count=len(intervals),plot_order=dict(
                comparison=['Somatic items','Person-level','Affective items'],
                earlier_china=['Somatic items','Person-level','Equal-weight','Affective items'],
                earlier_overseas=['ELSA','SHARE','HRS','MHAS']))
    return fig,info

if __name__=='__main__':
    f,data=build()
    export(f,STEM,'abcd',**data)
