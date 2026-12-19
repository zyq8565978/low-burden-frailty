"""Figure 2. One editable canvas with matched columns and original 600 dpi data layers."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common_v5 import *
import matrix_part as matrices
import swarm_part as swarm

TITLES = ['Overall (4 cohorts, n = 9,810)', 'HRS · US (n = 1,066)', 'ELSA · England (n = 973)',
          'SHARE · Europe (n = 6,501)', 'MHAS · Mexico (n = 1,270)', 'External CHARLS · China (n = 3,586)']
def build():
    fig = chart(182.)
    main = matrices.draw(fig)
    upper = [a for a in fig.axes if (a.get_gid() or '').startswith('matrix_')]
    centre = lambda a: (a.get_position().x0+a.get_position().width/2)*fig.ww
    centres = np.array([centre(a) for a in upper])
    check(len(upper)==3 and np.allclose(centres,[48.2,103.5,158.8],rtol=0,atol=1e-9)
          and np.ptp(np.diff(centres))<1e-9,'Three evenly spaced matrix centre lines')
    check([r['displayed'] for r in main['cells'] if r['focus']]==[
            ['0.817','[0.802, 0.832]'],['+0.047','[0.041, 0.053]'],
            ['+0.078','(+10.6%)','[0.072, 0.084]']],
          'The three primary estimates and confidence intervals')
    check([r['displayed'][1] for r in main['cells'] if r['kind']=='two-set range']==[
            '(0.749–0.782)','(0.806–0.822)'],'Ranges use parentheses')
    top_labels=list(fig.texts)
    a_tag=next(t for t in top_labels if t.get_text()=='a')
    d_tag=toptext(fig,a_tag.get_position()[0]*fig.ww,95.45,'d',10.,True)
    detail=swarm.draw(fig,centres)
    check([v['title'] for v in detail['panels']]==TITLES,'Six cohort titles in reading order')
    check(detail['total_n']==13396 and detail['ranked_features_checked']==42,
          'All five representative questionnaires and seven indicators')
    lower=[a for a in fig.axes if (a.get_gid() or '').startswith('d_swarm_')]
    panel_centres=np.array([centre(a) for a in lower]).reshape(2,3)
    x_error=float(np.abs(panel_centres-centres).max())
    check(len(lower)==6 and x_error<1e-8,'All six swarm axes are centred under their matrix columns')
    def validate_graphics(boxes,dpi):
        scale=25.4/dpi
        anchors={s:b for s,b in boxes.values() if s in ('a','d') or s in TITLES}
        left_error=abs(anchors['a'].x0-anchors['d'].x0)*scale
        centre_err=max(abs((anchors[t].x0+anchors[t].x1)*scale/2-centres[i%3]) for i,t in enumerate(TITLES))
        bottom=max(fig.hh-b.y0*scale for tid,(s,b) in boxes.items() if tid in top_ids)
        top=min(fig.hh-b.y1*scale for tid,(s,b) in boxes.items() if tid not in top_ids)
        gap=top-bottom
        require(left_error<1e-6 and centre_err<1e-6,'Upper and lower tag and title alignment')
        require(bottom<=86 and top>=93.5 and gap>=7.5,'Section separation '+str((bottom,top,gap)))
        return dict(column_header_alignment_error_mm=float(centre_err),tag_a_d_error_mm=float(left_error),
                    text_gap_mm=float(gap),upper_text_end_mm=float(bottom),lower_text_start_mm=float(top))
    top_ids={id(t) for t in top_labels}
    fig.validate_graphics=validate_graphics
    fig.canvas.draw()
    ad=abs(a_tag.get_window_extent().x0-d_tag.get_window_extent().x0)*25.4/fig.dpi
    check(ad<1e-8 and d_tag.get_weight()=='bold' and d_tag.get_fontsize()==10.,
          'Panel d in 10 pt bold, aligned with panel a')
    return fig,dict(**main,**detail,column_centres_mm=centres.tolist(),swarm_axes_centres_mm=panel_centres.tolist(),
                    max_column_alignment_error_mm=x_error,panel_d_a_alignment_error_mm=float(ad),
                    gutter_mm=7.5,upper_zone_mm=[0.,86.],lower_zone_mm=[93.5,182.],
                    layout='Three equal-pitch matrix columns, with the six swarm axes translated without scaling.')

if __name__=='__main__':standalone('Figure_2',build)
