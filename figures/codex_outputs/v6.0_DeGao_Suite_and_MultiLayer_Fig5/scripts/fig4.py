"""Dual 2 by 3 grids on one 183 by 188 mm canvas."""
from common_v6 import *
import subgroups, decision_curves

def build():
    fig=chart(188.)
    left=np.array([16.85,73.45,130.05])
    width=50.35
    a=toptext(fig,1.15,4.45,'a',10,True)
    top=subgroups.draw(fig,left,width)
    top_ids={id(obj) for obj in fig.findobj(Text)}
    b=toptext(fig,1.15,104.0,'b',10,True)
    bottom=decision_curves.draw(fig,left,width)
    bars={ax.get_gid():ax for ax in fig.axes if ax.get_gid()}
    frames={}
    for name,title,slot,n in decision_curves.PANELS:
        hi=bars['a_'+name]
        lo=bars['b_'+name]
        x,y,w,h=hi.get_position().bounds
        x2,y2,w2,h2=lo.get_position().bounds
        dx=abs(x-x2)*fig.ww
        dw=abs(w*1.156-w2)*fig.ww
        check(max(dx,dw)<1e-8 and hi.get_title()==lo.get_title()==title,'Frame alignment and title '+name)
        frames[name]=dict(left_mm=x*fig.ww,right_mm=(x2+w2)*fig.ww,dx_mm=dx,dw_mm=dw)
    fig.canvas.draw()
    top_ids.update(id(t) for ax in fig.axes[:6] for t in ax.findobj(Text))
    def clearance(boxes,dpi):
        f=25.4/dpi
        y0=max(fig.hh-rect.y0*f for obj,(_,rect) in boxes.items() if obj in top_ids)
        y1=min(fig.hh-rect.y1*f for obj,(_,rect) in boxes.items() if obj not in top_ids)
        same=abs(boxes[id(a)][1].x0-boxes[id(b)][1].x0)*f
        titles=[]
        for name,title,slot,_ in decision_curves.PANELS:
            coords=[(r.x0+r.x1)*.5*f for label,r in boxes.values() if label==title]
            require(len(coords)==2,'Matched titles for '+title)
            titles.append(abs(coords[0]-coords[1]))
        require(max(titles)<.05 and same<.01,'Title alignment '+str(titles))
        require(y0<=95 and y1>=101.5 and y1-y0>=6.5,'Measured text bands '+str((y0,y1)))
        return dict(a_bottom_mm=y0,b_top_mm=y1,separator_mm=y1-y0,letter_alignment_error_mm=same,
                    maximum_title_alignment_error_mm=float(max(titles)))
    fig.validate_graphics=clearance
    return fig,dict(subgroups=top,decisions=bottom,frames=frames,
                    column_left_mm=list(left),column_width_mm=width,
                    upper_range_mm=[0,95],lower_range_mm=[101.5,188],
                    curve_scope='Shape-preserving paths through released knots only. No additional numerical estimates.')
