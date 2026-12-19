"""Figure 5, v8. Wide three-panel UpSet with a shared-row, dual-scale source panel."""
from common_v8 import *
from fig5_data import load, ORDER, ROWS, CI
from matplotlib import patheffects as effects

STEM='Figure_5'
LEFT=13.7
WIDTH=25.4
PILOT_LEFT=47.8
RIGHT=99.6
R_END=180.
GAP=77.2
H1=3.35
BAR=.205

def _exact(t,actual,expected,name):
    a=np.asarray(actual,dtype=float)
    b=np.asarray(expected,dtype=float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),name)
    err=float(np.abs(a-b).max(initial=0.))
    require(err<1e-12,name+' '+str(err))
    t.artist_checks[name]=dict(count=int(a.size),max_error=err)

def _matches(t,obj,x,y,name):
    _exact(t,obj.get_xydata(),np.c_[x,y],name)

def _limits(t,group,loc,triples,orientation,name):
    spans=np.asarray(group.lines[2][0].get_segments())
    ends=np.asarray(triples)[:,1:3]
    index=0 if orientation=='h' else 1
    _exact(t,spans[:,:,index],ends,name+' limits')
    _exact(t,spans[:,:,1-index],np.repeat(np.array(loc)[:,None],2,axis=1),name+' placement')

def _errors(triples):
    d=np.asarray(triples)
    return np.array([d[:,0]-d[:,1],d[:,2]-d[:,0]])

def _axis(fig,name,x,top,width,height):
    ax=box(fig,x,top,width,height)
    ax.set_gid(name)
    ax.set_facecolor(WHITE)
    ax.grid(False)
    ax.tick_params(axis='both',direction='out',length=2.2,width=.5,labelsize=6.1,pad=1.72,colors=INK)
    for k in ['top','right']:ax.spines[k].set_visible(False)
    for k in ['left','bottom']:
        ax.spines[k].set_linewidth(.55)
        ax.spines[k].set_color(INK)
    return ax

def _twins(fig,t,top,bottom):
    """Keep a common zero origin per axis and a shared, unshifted cohort row."""
    a=_axis(fig,'external_response',LEFT,top,WIDTH,bottom-top)
    p=_axis(fig,'pilot_weight',PILOT_LEFT,top,WIDTH,bottom-top)
    for ax,x,maximum,ticks,caption,legend,col in [
            (a,LEFT,.025,[0,.005,.010,.015,.020,.025],'ΔAUROC (95% CI)','External response',HERO),
            (p,PILOT_LEFT,.135,[0,.045,.090,.135],'AUROC','10% pilot weight',ACCENT)]:
        ax.set_ylim(4,0)
        ax.set_xlim(0,maximum)
        ax.set_yticks([])
        ax.set_xticks(ticks,['0' if v==0 else f'{v:.3f}' for v in ticks])
        ax.tick_params(axis='x',labelsize=5.65)
        _exact(t,ax.get_xlim(),[0,maximum],ax.get_gid()+' scale')
        key(fig,x+(.53 if ax is a else 3.2),top-4.26,'s',col,legend,size=6.05,ms=3.65)
        toptext(fig,x+WIDTH/2,bottom+6.84,caption,6.8,ha='center')
    triples=t.s['A'].loc[ROWS,CI].to_numpy(float)
    pilot=t.pilot.loc[ROWS].to_numpy(float)
    rows=np.arange(len(ROWS))+.5
    total=float(triples[:,0].sum())
    _exact(t,[t.total[0],total],[.047,.047],'External total')
    total_label='Total = '+num(t.total[0],True)
    require(total_label=='Total = +0.047','External total formatted')
    toptext(fig,45.9,top-4.26,total_label,6.05,True,ha='right',color=INK).set_gid('external_total')
    label_end=LEFT-2.35
    for i,(name,y) in enumerate(zip(ROWS,rows)):
        ypos=top+y*(bottom-top)/4
        toptext(fig,label_end,ypos,name,6.35,ha='right')
        for ax,kind,v,col,right in [(a,'External',triples[i,0],HERO,45.9),
                                     (p,'Pilot',pilot[i],ACCENT,79.8)]:
            require(0<v<ax.get_xlim()[1],kind+' bar in range')
            r=ax.barh(y,v,height=BAR,color=col,edgecolor='none',linewidth=0,zorder=2.5)[0]
            r.set_gid(kind.lower()+'_paired_'+name)
            _exact(t,[r.get_x(),r.get_width(),r.get_y()+r.get_height()/2],[0,v,y],kind+' paired bar '+name)
            toptext(fig,right,ypos,num(v,kind=='External'),6.1,ha='right')
    # MHAS crosses zero. Keep the negative tail and both caps visible in the
    # reserved white gutter. The stroke underneath the ink separates it from
    # the dark bars in every palette. No trim, rescaling or imputation.
    wh=a.errorbar(triples[:,0],rows,xerr=_errors(triples),fmt='none',ecolor=INK,
                  elinewidth=.64,capsize=1.87,capthick=.64,zorder=4,clip_on=False)
    _limits(t,wh,rows,triples,'h','External 95% confidence intervals')
    require(len(wh.lines[1])==2 and len(wh.lines[2])==1,'Both interval caps and whiskers')
    for i,cap in enumerate(wh.lines[1]):
        _matches(t,cap,triples[:,i+1],rows,'External interval cap '+str(i+1))
    for obj,tag in zip([*wh.lines[1],*wh.lines[2]],['lower','upper','whiskers'],strict=True):
        obj.set_gid('external_ci_'+tag)
        obj.set_clip_on(False)
        obj.set_path_effects([effects.Stroke(linewidth=1.18,foreground=WHITE),effects.Normal()])
        require(not obj.get_clip_on() and obj.get_visible(),'Whisker remains visible')
    min_cap_mm=LEFT+triples[:,1].min()*WIDTH/.025
    clearance=float(min_cap_mm-label_end-1.18*25.4/144)
    minimum_width=float(WIDTH*triples[:,0].min()/.025)
    _exact(t,triples[ROWS.index('MHAS')],[.002,-.001,.005],'MHAS interval across zero')
    check(clearance>1 and triples[:,2].max()<.025 and minimum_width>2,
          'All source intervals visible with negative-tail clearance and aligned bars',
          left_cap_clearance_mm=clearance,minimum_bar_mm=minimum_width)
    t.source_panel=dict(order=ROWS,external=triples,pilot=pilot,external_range=[0,.025],pilot_range=[0,.135],
        external_whiskers=len(triples),caps=2*len(triples),total_label=total_label,
        min_bar_mm=minimum_width,min_cap_to_label_mm=clearance)
    return a,p

def _upset(fig,t):
    x=t.x
    left=26.7
    width=R_END-left
    top,h,mid,hm,bot,hb=10.9,19.9,32.95,12.,46.9,16.55
    high=_axis(fig,'combination_auc',left,top,width,h)
    gain=_axis(fig,'combination_uplift',left,mid,width,hm)
    mat=_axis(fig,'combination_membership',left,bot,width,hb)
    key(fig,139.45,H1,'o',HERO,'Full model',size=6.1,ms=3.7)
    key(fig,156.5,H1,'o',BASELINE,'Disease baseline',fill=WHITE,size=6.1,ms=3.7)
    for ax in [high,gain,mat]:
        ax.set_xlim(-.6,14.6)
        ax.set_xticks([])
        for sep in (3.5,9.5,13.5):
            ax.axvline(sep,color=LINK,ls=(0,(2.3,2.4)),lw=.47,zorder=1.3)
    xpos=lambda j:left+(j+.6)*width/15.2
    card=[]
    for n in range(1,5):
        chosen=[i for i,q in enumerate(t.q) if len(q['members'])==n]
        card.append(len(chosen))
        x1=xpos(min(chosen)-.40)
        x2=xpos(max(chosen)+.40)
        fig.add_artist(mpl.lines.Line2D(np.array([x1,x1,x2,x2])/fig.ww,1-np.array([9.9,9.16,9.16,9.9])/fig.hh,
                      transform=fig.transFigure,lw=.48,color=MUTED,zorder=8))
        title=f'{n} cohort'+('s' if n>1 else '')
        toptext(fig,(x1+x2)/2,7.1,title,5.86,ha='center')
    check(card==[4,6,4,1],'Fifteen non-empty combinations in four cardinality groups')
    high.set_ylim(.692,.842)
    label_y(high,[.70,.74,.78,.82])
    toptext(fig,left-10.0,top+h/2,'CHARLS AUROC',6.42,ha='center',rotation=90)
    high.axhline(t.full[-1,0],color=INK,lw=.57,ls=(0,(3.2,2.8)),zorder=1.7)
    stems=high.vlines(x,t.base[:,0],t.full[:,0],lw=1.4,color=HERO,alpha=.32,zorder=2.1)
    stems.set_gid('combination_stems')
    _exact(t,np.asarray(stems.get_segments())[:,:,1],np.c_[t.base[:,0],t.full[:,0]],'Full and baseline stem endpoints')
    circ=high.plot(x,t.base[:,0],ls='none',marker='o',mfc=WHITE,mec=BASELINE,mew=.83,ms=3.65,zorder=4)[0]
    circ.set_gid('disease_reference_points')
    _matches(t,circ,x,t.base[:,0],'Baseline scores')
    wh=high.errorbar(x,t.full[:,0],yerr=_errors(t.full),fmt='none',color=HERO,ecolor=HERO,elinewidth=.78,
                     capsize=1.4,capthick=.64,zorder=2.8)
    _limits(t,wh,x,t.full,'v','Full model')
    for i,(j,v) in enumerate(zip(x,t.full[:,0])):
        final=i==14
        glyph=high.plot([j],[v],ls='none',marker='D' if final else 'o',mfc=HERO,mec=INK if final else WHITE,
                        ms=4.5 if final else 4.05,mew=.71 if final else .48,zorder=5)[0]
        glyph.set_gid('combination_score_'+str(i+1))
        _matches(t,glyph,[j],[v],'Combination score '+str(i+1))
    gain.set_ylim(0,.072)
    label_y(gain,[0,.03,.06])
    toptext(fig,left-10.,mid+hm/2,'ΔAUROC',6.42,ha='center',rotation=90)
    bars=gain.bar(x,t.gain[:,0],width=.46,color=ACCENT,linewidth=0,zorder=2.2)
    for i,r in enumerate(bars):r.set_gid('response_gain_'+str(i+1))
    _exact(t,[b.get_height() for b in bars],t.gain[:,0],'Fifteen paired gains')
    wh=gain.errorbar(x,t.gain[:,0],yerr=_errors(t.gain),fmt='none',color=INK,ecolor=INK,elinewidth=.7,capsize=1.46,capthick=.62,zorder=3)
    _limits(t,wh,x,t.gain,'v','Paired increments')
    mat.set_ylim(4,0)
    mat.set_axis_off()
    margin=_axis(fig,'training_sizes',left-14.48,bot,7.86,hb)
    margin.set_xlim(0,t.size.max())
    margin.set_ylim(4,0)
    margin.set_axis_off()
    for i,(name,v) in enumerate(zip(ROWS,t.size)):
        y=bot+(i+.5)*hb/4
        toptext(fig,left-15.75,y,name,5.95,True,ha='right')
        r=margin.barh(i+.5,v,height=.46,color=MUTED,linewidth=0)[0]
        r.set_gid('training_size_'+name)
        _exact(t,[r.get_width()],[v],'Displayed size for '+name)
        toptext(fig,left-1.05,y,f'{v:.1f}k',5.55,ha='right')
        guide=mat.plot([-.52,14.52],[i+.5,i+.5],lw=.4,c=GUIDE,ls=(0,(1,2.6)),zorder=.5)[0]
        guide.set_gid('membership_guide_'+name)
    for j,entry in enumerate(t.q):
        sel=[i+.5 for i,n in enumerate(ROWS) if n in entry['members']]
        off=[i+.5 for i,n in enumerate(ROWS) if n not in entry['members']]
        if len(sel)>1:
            mat.plot([j,j],[min(sel),max(sel)],lw=1.5,c=INK,zorder=2)
        for ids,col,ms,layer,tag in [(sel,INK,4.3,3,'selected'),(off,GUIDE,3.57,1,'other')]:
            if not ids:continue
            line=mat.plot([j]*len(ids),ids,'o',mfc=col,mec=col,mew=0,ms=ms,zorder=layer)[0]
            line.set_gid('membership_'+tag+'_'+str(j+1))
            _matches(t,line,[j]*len(ids),ids,tag+' combination '+str(j+1))
    check(True,'Combination baselines, full scores, intervals, increments and four source rows verified from artists')
    return high,gain,mat

def _efficiency(fig,t,top,bottom):
    width=R_END-RIGHT
    h=21.7
    bot=top+h+7.2
    bh=bottom-bot
    high=_axis(fig,'policy_auc',RIGHT,top,width,h)
    low=_axis(fig,'policy_differences',RIGHT,bot,width,bh)
    b=t.b
    target=t.chosen
    for ax in (high,low):
        ax.set_xlim(16,104)
        span=ax.axvspan(target-2.6,target+2.6,color=TINT,alpha=.55,lw=0,zorder=.35)
        span.set_gid('budget_40_'+ax.get_gid())
        ax.axvline(t.planned,color=MUTED,ls=(0,(1,2.35)),lw=.61,zorder=1)
    high.set_ylim(.769,.839)
    high.set_xticks([])
    label_y(high,[.78,.80,.82])
    toptext(fig,RIGHT-10.,top+h/2,'CHARLS AUROC',6.42,ha='center',rotation=90)
    high.axhline(t.full[-1,0],color=INK,lw=.57,ls=(0,(3.2,2.8)),zorder=1.92)
    for u,col,policy in [(t.g,HERO,'guided'),(t.r,ACCENT,'random')]:
        intervals=u[CI].to_numpy()
        require(intervals.min()>.769 and intervals.max()<.839,'Policy limits in view')
        poly=high.fill_between(b,u.lower95,u.upper95,color=col,alpha=(.12 if policy=='guided' else .11),lw=0,zorder=1.65)
        poly.set_gid('interval_'+policy)
        vv=poly.get_paths()[0].vertices
        for idx,k in enumerate(b):
            _exact(t,np.unique(vv[vv[:,0]==k,1]),intervals[idx,1:],policy+' interval '+str(k))
    rnd=high.plot(b,t.r.estimate,color=ACCENT,lw=1.18,ls=(0,(4,2.2)),marker='s',
                  mfc=WHITE,mec=ACCENT,mew=.93,ms=3.77,zorder=3)[0]
    guide=high.plot(b,t.g.estimate,color=HERO,lw=1.34,marker='o',mfc=HERO,
                    mec=WHITE,mew=.56,ms=4.3,zorder=4)[0]
    rnd.set_gid('policy_random')
    guide.set_gid('policy_guided')
    _matches(t,rnd,b,t.r.estimate,'Random policy scores')
    _matches(t,guide,b,t.g.estimate,'Guided policy scores')
    g=t.g.loc[target,'estimate']
    r=t.r.loc[target,'estimate']
    high.plot(target,g,'o',mfc=HERO,mec=WHITE,mew=.72,ms=5.75,zorder=5)
    high.plot(b[-1],t.full[-1,0],'D',mfc=INK,mec=WHITE,mew=.52,ms=5.35,zorder=6)
    # Both keys are anchored in white margins, away from the data.
    y=top-4.26
    toptext(fig,RIGHT-11.2,y,f'At {target}% budget',6.05,True)
    key(fig,110.1,y,'o',HERO,'Shapley-guided  '+num(g),size=6.05,line='-')
    key(fig,145.1,y,'s',ACCENT,'Random  '+num(r),fill=WHITE,size=6.05,line=(0,(3,1.8)))
    low.set_ylim(-.006,.030)
    label_y(low,[0,.01,.02,.03])
    toptext(fig,RIGHT-10.,bot+bh/2,'ΔAUROC',6.42,ha='center',rotation=90)
    low.axhline(0,lw=.66,color=INK,zorder=1.82)
    for df,delta,mk,col,face,desc in [(t.p,-1.15,'o',HERO,HERO,'guided_minus_random'),
                                      (t.f,1.15,'D',ACCENT,WHITE,'full_minus_guided')]:
        z=df.iloc[:-1]
        require(z.lower95.min()>-.006 and z.upper95.max()<.030,'Paired limits in view')
        xs=z.index+delta
        obj=low.errorbar(xs,z.estimate,yerr=_errors(z.to_numpy()),fmt=mk,color=col,mfc=face,mec=col,
                          ms=3.7,mew=.82,ecolor=col,elinewidth=.88,capsize=1.6,capthick=.68,zorder=4)
        obj.lines[0].set_gid(desc)
        _matches(t,obj.lines[0],xs,z.estimate,desc)
        _limits(t,obj,xs,z.to_numpy(),'v',desc)
    y=bot-3.53
    paired=t.p.loc[target]
    label='Guided − Random  '+num(paired.estimate,True)+' (95% CI '+num(paired.lower95)+'–'+num(paired.upper95)+')'
    toptext(fig,RIGHT-11.2,y,f'At {target}% budget',6.05,True)
    key(fig,108.3,y,'o',HERO,label,size=5.86,ms=3.48)
    key(fig,155.35,y,'D',ACCENT,'Full − Guided  '+num(t.f.loc[target,'estimate']),fill=WHITE,size=5.86,ms=3.48)
    low.set_xticks(b,[str(k)+'%' for k in b])
    toptext(fig,RIGHT+width/2,bottom+6.84,'Training labels used',6.8,ha='center')
    check(True,'Five policy budgets, CI band edges, four paired differences per series and whiskers verified')
    return high,low

def build():
    t=load()
    t.artist_checks={}
    fig=chart(136.)
    top=77.4
    bottom=fig.hh-10.1
    row2=top-9.2
    heading(fig,3.05,H1,'a','Coalition performance & response uplift across 15 source combinations')
    heading(fig,3.05,row2,'b','External & pilot source Shapley values')
    heading(fig,GAP,row2,'c','Value-guided training label efficiency')
    u=_upset(fig,t)
    twins=_twins(fig,t,top,bottom)
    d=_efficiency(fig,t,top,bottom)
    mm=lambda ax:np.array(ax.get_position().bounds)*[183,fig.hh,183,fig.hh]
    for ax in twins:
        require(abs(mm(ax)[[1,3]].sum()-mm(d[0])[[1,3]].sum())<1e-10,'Second-row top alignment')
        require(abs(mm(ax)[1]-mm(d[1])[1])<1e-10,'Second-row bottom alignment')
    for collection in (u,d):
        require(all(np.max(np.abs(mm(ax)[[0,2]]-mm(collection[0])[[0,2]]))<1e-10 for ax in collection),'Aligned tracks')
    check(np.allclose(mm(twins[0])[1:],mm(twins[1])[1:],rtol=0,atol=1e-12),'Identically sized and aligned source subcolumns')
    for ax in fig.axes:
        require(not ax.spines['top'].get_visible() and not ax.spines['right'].get_visible(),'Open top and right edges')
        require(not any(p.get_visible() for p in ax.get_xgridlines()+ax.get_ygridlines()),'Axes grid off')
        require(mpl.colors.to_hex(ax.get_facecolor())=='#ffffff','White canvas')
    check(True,'Pure white panels, matched lower edges, no gridlines, and upward-aligned tracks')
    return fig,dict(**t.evidence,coalition_count=len(t.q),training_combination_counts=[4,6,4,1],
        layout='Wide UpSet with two source scales',source_panel=t.source_panel,
        external_total=t.total,displayed_weight_order=ROWS,
        bar_height=BAR,highlight_alpha=.55,
        selected_budget_auroc=[t.g.at[t.chosen,'estimate'],t.r.at[t.chosen,'estimate']],
        paired_estimate_40=t.p.loc[t.chosen].to_dict(),full_minus_guided_40=t.f.loc[t.chosen].to_dict(),
        axis_boxes_mm={ax.get_gid():mm(ax) for ax in fig.axes},white_canvas=True,
        heatmap_in_fig5=False,candy_strip_present=False,upset_horizontal_guides=4,
        artist_checks=t.artist_checks,max_artist_error=max(q['max_error'] for q in t.artist_checks.values()))
