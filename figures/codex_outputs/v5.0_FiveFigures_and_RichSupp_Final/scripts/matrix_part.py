"""Figure 2a–c. Draw three 3×3 matrices directly onto the shared figure."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common_v5 import *

from fig2_inputs import ROW_NAMES,extract,fmt
from matplotlib.patches import Rectangle
LEFTS=(24.5,79.8,135.1)
TOP=18.
UNIT=15.8
SIDE=3*UNIT
PALETTES=[('#F5EEEC','#F2B5AC','#DF5E53'),('#FAF5EC','#F5CF9F','#E08B3E'),('#EEF4F6','#96C0CB','#2B758B')]
LIMITS=[(.70,.85),(0,.14),(0,.12)]
def column_text():
    cols=[[('Low deficit',),('Pre-frailty',),('Frailty',)],
          [('Over','demographics'),('Over','diseases'),('Past history',)]]
    return cols+[[('Model I','vs mean'),('Model II','vs mean'),('Model II','vs best')]]
def textcolor(bg):
    def luminance(col):
        v=np.array(mpl.colors.to_rgb(col))
        return np.dot(np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4),[.2126,.7152,.0722])
    lum=luminance(bg)
    contrast=(lum+.05)/(luminance('#111318')+.05)
    if contrast>=4.5:return '#111318',float(contrast)
    return '#FFFFFF',float(1.05/(lum+.05))
def bar(fig,idx,x,cmap):
    lo,hi=LIMITS[idx]
    cb=box(fig,x,72.5,SIDE,3)
    cb.set_axis_off()
    edges=np.linspace(lo,hi,257)
    cb.pcolormesh(edges,[0,1],((edges[1:]+edges[:-1])/2)[None,:],cmap=cmap,vmin=lo,vmax=hi,
                  shading='flat',edgecolors='face',linewidth=.58,rasterized=False)
    cb.set(xlim=(lo,hi),ylim=(0,1))
    ticks=np.linspace(lo,hi,4 if idx==0 else 5)
    for k,t in enumerate(ticks):
        cb.plot([t,t],[0,-.23],lw=.55,c=grey,clip_on=False)
        x_mm=x+SIDE*k/(len(ticks)-1)
        toptext(fig,x_mm,78.63,fmt(t),5.8,ha='left' if k==0 else 'right' if k==len(ticks)-1 else 'center')
    toptext(fig,x+SIDE/2,83.15,'AUROC' if idx==0 else 'ΔAUROC',6.45,ha='center')
    check(np.allclose(cb.get_position().bounds,[x/fig.ww,(fig.hh-75.5)/fig.hh,SIDE/fig.ww,3/fig.hh],rtol=0,atol=1e-10),
          'Equal-width 47.4 × 3 mm colour scale '+str(idx+1))
def draw(fig):
    scheme=1
    panels=extract(scheme)
    check(fig.ww==183. and fig.hh==182., "Figure 2 size for matrices")
    titles=['Discrimination in CHARLS (AUROC)',
            'Added value of responses (ΔAUROC)','Cross-national training gain (ΔAUROC)']
    focus=[2,1,1]
    cols=column_text()
    for row,label in enumerate(ROW_NAMES):
        toptext(fig,22.5,TOP+UNIT*(row+.5),label,6.9,False,ha='right')
    placed=[];texts=[]; summary=[]
    for j,(matrix,x,palette) in enumerate(zip(panels,LEFTS,PALETTES)):
        tag='abc'[j]
        toptext(fig,x-3.8,4.95,tag,8.5,True)
        toptext(fig,x,4.95,titles[j],6.64,True)
        ax=box(fig,x,TOP,SIDE,SIDE)
        ax.set_gid("matrix_"+tag)
        ax.set(xlim=(0,3),ylim=(3,0))
        ax.set_axis_off()
        dims=ax.get_position().bounds
        check(np.allclose([dims[2]*183,dims[3]*fig.hh],[47.4,47.4],rtol=0,atol=1e-9),
              'Square panel '+tag+' exactly 47.4 mm')
        cmap=mpl.colors.LinearSegmentedColormap.from_list('v5_'+tag,palette,N=2049)
        norm=mpl.colors.Normalize(*LIMITS[j])
        for col,labels in enumerate(cols[j]):
            for k,s in enumerate(labels):
                toptext(fig,x+UNIT*(col+.5),12.7+(k-(len(labels)-1)/2)*3.05,s,6.05,col==focus[j],ha='center')
        for i,row in enumerate(matrix):
            for k,cell in enumerate(row):
                v,low,high=cell['values']
                require(0<=norm(v)<=1,'Outside colour scale')
                bg=cmap(norm(v));fg,contrast=textcolor(bg)
                primary=(i==2 and k==focus[j])
                gid=f'matrix_{tag}_r{i+1}_c{k+1}'
                patch=Rectangle((k,i),1,1,fc=bg,ec='white',lw=.6,zorder=2,clip_on=False)
                patch.set_gid(gid)
                ax.add_patch(patch)
                main=('+' if j>0 else '')+fmt(v)
                interval=f'({fmt(low)}–{fmt(high)})' if cell['kind']=='two-set range' else f'[{fmt(low)}, {fmt(high)}]'
                if j==2:
                    components=[(main,-3.52,6.55,False),('(+%s%%)'%cell['relative_pct'],0.,5.15,False),
                                (interval,3.28,5.1,False)]
                else:
                    components=[(main,-2.,6.8,False),(interval,2.03,5.2,False)]
                group=[]
                for label,delta,pt,bold in components:
                    t=toptext(fig,x+(k+.5)*UNIT,TOP+(i+.5)*UNIT+delta,label,pt,bold,ha='center',color=fg)
                    group.append(t)
                placed.append(patch);texts.append(group)
                summary.append(dict(id=gid,panel=tag,row=i+1,col=k+1,focus=primary,contrast=round(contrast,3),
                            displayed=[s[0] for s in components],**cell))
        bar(fig,j,x,cmap)
    mm_per_px=25.4/fig.dpi
    fig.canvas.draw()
    ratios=[]; paddings=[]
    for patch,group,record in zip(placed,texts,summary):
        b=patch.get_window_extent()
        w,h=b.width*mm_per_px,b.height*mm_per_px
        ratios.append(abs(w/h-1))
        require(abs(w-UNIT)<1e-8 and abs(h-UNIT)<1e-8 and ratios[-1]<1e-4,'Non-square cell')
        for t in group:
            q=t.get_window_extent()
            paddings.append(min(q.x0-b.x0,b.x1-q.x1,q.y0-b.y0,b.y1-q.y1)*mm_per_px)
        record.update(width_mm=round(float(w),9),height_mm=round(float(h),9),aspect_error=ratios[-1])
    count=sum(c['kind']=='95% CI' for c in summary)
    check(count==25 and sum(c['focus'] for c in summary)==3,'Interval and focus cell counts')
    check(len(ratios)==27 and max(ratios)<1e-4 and min(paddings)>.6,'All 27 squares and text padding')
    check(min(c['contrast'] for c in summary)>=4.5,'Text contrast of every cell')
    return dict(scheme=scheme,total_cells=len(ratios),cell_size_mm=[UNIT,UNIT],matrix_size_mm=[47.4,47.4],
        max_absolute_aspect_error=float(max(ratios)),min_cell_padding_mm=float(min(paddings)),ci_count=count,range_count=27-count,
        source_precision='Decimal half-up, 3 places. Relative gains use released paired differences and comparators.',
        cells=summary)
