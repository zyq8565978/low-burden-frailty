"""Offline figure production for LQR_FI_T1_2026. Run with python -I -B -X utf8 this_script.py.
All research inputs are read exclusively under the workbench's verified data directory.
The v5 engineering brief and the input file hashes are pinned for reproduction.
On rerun, previously existing files are kept and the new batch is put in a fresh subdirectory.
"""
from pathlib import Path
import os, sys, io, hashlib, json, re, collections, datetime, itertools, platform
sys.dont_write_bytecode=True
def no_net(event,args):
    if event.startswith("socket.") and event not in {"socket.__new__"}:
        raise PermissionError("Offline figures")
sys.addaudithook(no_net)
os.environ.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",SOURCE_DATE_EPOCH="1797465600")
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.text import Text
import pymupdf as fitz
from PIL import Image
import xml.etree.ElementTree as XML
TRACK="FullSuite_v5"
work_order_sha256="0baf2c32f5fd02da28cff316ea8faa8bcae04992879131d160a005a8259e1703"
OUT=Path(__file__).resolve().parent.parent
BASE=OUT.parent.parent
DATA=BASE/'data'
SPECS=BASE/'engineering_specs'
sha=lambda b:hashlib.sha256(b).hexdigest()
def require(value,err):
    if not value:raise ValueError(err)
def control_file(p,token):
    b=p.read_bytes()
    require(sha(b)==token, "Changed "+p.name)
    return b
def native(v):
    return json.loads(json.dumps(v,default=lambda a:a.tolist() if hasattr(a,'tolist') else str(a),ensure_ascii=False,allow_nan=False))
PAYLOADS={}
REPORTS=[]; TESTS=[]; TEST_DATA=[]; HASHES={}
def check(ok,label,**details):
    require(bool(ok),str(label))
    TESTS.append(str(label))
    if details:TEST_DATA.append(dict(test=str(label),details=native(details)))
control_file(BASE/"Codex_工程书_v5.0_五主图定稿_TabPFN增强图1_与_临床级详实补充材料Word.md",work_order_sha256)
pins={
 "Figure2_Frozen_Source_Map.csv": [
  "data/Fig2_T1/Figure2_Frozen_Source_Map.csv",
  "ad4de334202923acf003102e9f261b22eab0de22b7766c120ff80922edc9c121"
 ],
 "Figure2_Legend_EN.md": [
  "data/Fig2_T1/Figure2_Legend_EN.md",
  "711313404a5e6c18d62057b9d4244832520eee60162bf47f9531f392c15ab619"
 ],
 "Figure2_QC_CN.md": [
  "data/Fig2_T1/Figure2_QC_CN.md",
  "b894fadcca9385f6beabc64c36db5bd71019587e062a8020803a1456f79ed367"
 ],
 "matched_algorithms.csv": [
  "data/Fig2_T1/matched_algorithms.csv",
  "db99bc218a88e6b264b2e02641d4f6b51fe793a14f1b2231a44bfdd4ab27d86b"
 ],
 "matched_paired.csv": [
  "data/Fig2_T1/matched_paired.csv",
  "7cc5cd05fc37d382f12cf516fcfb8e47e296d78153c1532bdfe849c414c04ba8"
 ],
 "prospective_increment.csv": [
  "data/Fig2_T1/prospective_increment.csv",
  "b2c468e7d2f8433840b2c37f7b3c295246cebce7946f3044ad6a0ca5df480ab5"
 ],
 "prospective_vs_concurrent.csv": [
  "data/Fig2_T1/prospective_vs_concurrent.csv",
  "d1cbdacfad21ebff890d22520edf7d42280a85df2887dcb1f1e4d968b3315bd3"
 ],
 "T1_three_class.csv": [
  "data/Fig2_T1/T1_three_class.csv",
  "f80f59c111366dbe89e0fc5fff786791077479c283c15d8d46591ac26f95f25d"
 ],
 "T1_training_source_CIs.csv": [
  "data/Fig2_T1/T1_training_source_CIs.csv",
  "7abdb50eb80191f535a58c40281883f59366aad2b26a15b292d8d7d7b5fa7599"
 ],
 "Table2_country_comparison.csv": [
  "data/Fig2_T1/Table2_country_comparison.csv",
  "d29d4eed4655b11dc21a61c0ffac242b3509e5e5049bfc2bdbcc705ad37f32d7"
 ],
 "A4_representative_forms.csv": [
  "data/FiveCohort_Main_Fig3_4_5/A4_representative_forms.csv",
  "1af363cd6de368238a8d9724b070e8692c4c4cd4eba2ebaf59b16d28ebfb549e"
 ],
 "C9_dca.csv": [
  "data/FiveCohort_Main_Fig3_4_5/C9_dca.csv",
  "80a7a9c13541293c15411ae1f641808d6d104053ac8d679d6e89b0ad84360d64"
 ],
 "C9_selected_forms.csv": [
  "data/FiveCohort_Main_Fig3_4_5/C9_selected_forms.csv",
  "c46647493c3b7a1f24871e8f3e3efc01a14baf4d7c6e9d24805e20accfb0da43"
 ],
 "C9_threshold.csv": [
  "data/FiveCohort_Main_Fig3_4_5/C9_threshold.csv",
  "ba832de441cb1d075552dff41f3dbf79b46748a7faf12bbf166f8de9a9458687"
 ],
 "fig_03_data.xlsx": [
  "data/FiveCohort_Main_Fig3_4_5/fig_03_data.xlsx",
  "5165a35785531af9d5aa06851295346f55a2c73b9cc09a10b1473dd2100ddb97"
 ],
 "fig_03_five_cohorts.svg": [
  "data/FiveCohort_Main_Fig3_4_5/fig_03_five_cohorts.svg",
  "7d4d74a65c224c2580c3a6d8ce149b7b48e3627114de840e15c349d820f89e97"
 ],
 "fig_04_data.xlsx": [
  "data/FiveCohort_Main_Fig3_4_5/fig_04_data.xlsx",
  "b1fa5fe605dfe791f355ea3f1a7a2ab70f84b58606c2841d968d0ce1343ae3bd"
 ],
 "fig_04_five_cohorts.svg": [
  "data/FiveCohort_Main_Fig3_4_5/fig_04_five_cohorts.svg",
  "2f97b856674c7917aa50dfc938bf76e87efa74e6aa171ca696552a3becb881d9"
 ],
 "redraw_34_ref.py": [
  "data/FiveCohort_Main_Fig3_4_5/redraw_34_ref.py",
  "455170951715731bd61b7307d77ab3963cb85ce33e21221e5550289413e739c7"
 ],
 "redraw_fig5_ref.py": [
  "data/FiveCohort_Main_Fig3_4_5/redraw_fig5_ref.py",
  "ab5ad07b4b0d822a6f80403b948cd79068e6b9ba8d15e37fae060c87ca4cbb62"
 ],
 "style.json": [
  "data/FiveCohort_Main_Fig3_4_5/style.json",
  "daa9e58f866405e9e16d32e3698f20333997bdb10983be199faaad273435be94"
 ],
 "game_released_15_combinations.csv": [
  "data/Fig6_GameTheory_and_Innovations/game_released_15_combinations.csv",
  "bb3fb38b427769c27c47b9450135d59f6e92e4dc12030e4c6c0c85f3362912ea"
 ],
 "AB_coalitions.csv": [
  "data/Fig6_GameTheory_and_Innovations/AB_coalitions.csv",
  "871d628cbd52726691bf70edfd004e64746b78fcc7e11eebba42e721955b94b7"
 ],
 "A_contribution.csv": [
  "data/Fig6_GameTheory_and_Innovations/A_contribution.csv",
  "92b58da78ebffb92addeb3da6514a796ddc62ba71a5f251c44ed4d246d29f454"
 ],
 "C_budget.csv": [
  "data/Fig6_GameTheory_and_Innovations/C_budget.csv",
  "776d1a410529cf424ffc8e7552125b85601eca6406106835307b2702b7b97786"
 ],
 "C_paired.csv": [
  "data/Fig6_GameTheory_and_Innovations/C_paired.csv",
  "db9d6fc4fc653fb7d649de9e5ffbe67f7dff8cf24cf847b1fbb7990d917e4f8e"
 ],
 "C_development_value.csv": [
  "data/Fig6_GameTheory_and_Innovations/C_development_value.csv",
  "c564e115cfad0370975bef179d01195cb386ff8a321fb90f45206f4e7d96d864"
 ],
 "C_selection.csv": [
  "data/Fig6_GameTheory_and_Innovations/C_selection.csv",
  "2911f9987c6f7f38cd6faa0ab9d92c1c9691c4d90c02b192aa52461ded4b0b9b"
 ],
 "B_interaction.csv": [
  "data/Fig6_GameTheory_and_Innovations/B_interaction.csv",
  "30d500d9f7eeba07b97acf9c0529998a58d5b1fc96cf0534ffb32af4835b04ce"
 ],
 "game_budget_and_seed_sensitivity.csv": [
  "data/Fig6_GameTheory_and_Innovations/game_budget_and_seed_sensitivity.csv",
  "e8b4dbf99eead7e0421853a3871bab7c631dd9ecabbb2bac655a70c848aa7288"
 ]
}
P={'ink_primary':'#1A1C22','ink_secondary':'#4B5563','grid_subtle':'#E8EAED','nature_grey_ref':'#9A9FA6',
   'zero_line':'#6E737B','nature_coral_primary':'#E15A56','nature_coral_deep':'#C93B36','nature_teal_accent':'#2B7A78',
   'nature_slate_blue':'#3B6E9C','dca_tolerance_lines':{'10%':'#2E6F9E'}}
pins.update(json.loads((Path(__file__).parent/'input_pins.json').read_text('utf-8')))
def raw(name):
    name=str(name).replace(chr(92),'/')
    k,h=pins[name]
    p=(BASE/k).resolve()
    require(p.is_relative_to(DATA) and p.name==Path(name).name,'Source location')
    b=control_file(p,h)
    if k not in HASHES:check(True,'SHA-256 verified '+k)
    HASHES[k]=sha(b)
    return b
def table(name,**kwargs):
    return pd.read_csv(io.BytesIO(raw(name)),**kwargs)
fontfiles={}
for wt in ('normal','bold','italic','bolditalic'):
    path=Path(fm.findfont(fm.FontProperties(family='Times New Roman',weight='bold' if 'bold' in wt else 'normal',style='italic' if 'italic' in wt else 'normal'),fallback_to_default=False))
    face=fm.FontProperties(fname=path).get_name()
    check(face=='Times New Roman','Installed Times New Roman '+wt,path=str(path))
    check(path.resolve()==Path('C:/Windows/Fonts/'+{'normal':'times.ttf','bold':'timesbd.ttf','italic':'timesi.ttf','bolditalic':'timesbi.ttf'}[wt]).resolve(),'Windows typeface '+wt)
    fontfiles[wt]=str(path)
mpl.rcdefaults()
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'mathtext.fontset':'stix','font.size':6.2,'axes.labelsize':7.,'axes.unicode_minus':True,
    'axes.linewidth':.5,'text.color':P['ink_primary'],'axes.labelcolor':P['ink_primary'],
    'axes.edgecolor':P['ink_primary'],'xtick.color':P['ink_primary'],'ytick.color':P['ink_primary'],
    'xtick.labelsize':6.2,'ytick.labelsize':6.2,'xtick.major.width':.48,'ytick.major.width':.48,
    'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':2,'ytick.major.pad':2,
    'text.parse_math':False,'text.hinting':'none','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'svg.hashsalt':'LQR_FI_T1_2026_'+TRACK,'savefig.bbox':None,'savefig.facecolor':'white','figure.facecolor':'white',
    'figure.autolayout':False,'figure.constrained_layout.use':False,'hatch.linewidth':.38,'legend.fontsize':6.4})
def chart(height_mm,width_mm=183.):
    fig=plt.figure(figsize=(width_mm/25.4,height_mm/25.4),dpi=300,facecolor='white')
    fig.hh=height_mm
    fig.ww=width_mm
    fig.panels=[]
    return fig
def axis(fig,x,y,w,h):
    return fig.add_axes([x/fig.ww,y/fig.hh,w/fig.ww,h/fig.hh])
def txt(fig,x,y,s,size=6.2,bold=False,ha='left',va='center',**kwargs):
    kwargs.setdefault('fontsize',size)
    if 'fontweight' not in kwargs and 'weight' not in kwargs:kwargs['fontweight']='bold' if bold else 'normal'
    return fig.text(x/fig.ww,y/fig.hh,s,ha=ha,va=va,**kwargs)


from matplotlib.backends.backend_pdf import RendererPdf,Op
from matplotlib.backends.backend_svg import RendererSVG
from matplotlib.backends.backend_agg import RendererAgg
# Local horizontal type fitting for short percentages in narrow bars. Keep actual text
# in PDF and SVG. The font point size (vertical dimension) is never reduced.
base_draw=Text.draw
def fitted_text(t,renderer):
    factor=float(getattr(t,'_compress_x',1))
    if factor==1 or not t.get_visible() or not t.get_text():
        return base_draw(t,renderer)
    require(0.60<=factor<=1 and t.get_ha()=='center' and t.get_rotation()==0,'Type fitting')
    cx=t.get_transform().transform(t.get_unitless_position())[0]
    backend=renderer if isinstance(renderer,(RendererAgg,RendererSVG,RendererPdf)) else renderer._renderer
    if isinstance(backend,RendererAgg):
        def squeeze(buf,dpi):
            old=buf.shape[1]; new=int(round(old*factor))
            img=Image.fromarray(np.uint8(np.clip(buf*255+.5,0,255)))
            arr=np.asarray(img.resize((max(1,new),buf.shape[0]),resample=Image.Resampling.LANCZOS))
            return arr,(old-new)*.5,0
        backend.start_filter()
        try:return base_draw(t,renderer)
        finally:backend.stop_filter(squeeze)
    if isinstance(backend,RendererSVG):
        backend.writer.start('g',transform=f'matrix({factor} 0 0 1 {cx*(1-factor)} 0)')
        try:return base_draw(t,renderer)
        finally:backend.writer.end('g')
    if isinstance(backend,RendererPdf):
        orig_method=backend.draw_text
        def compressed(gc,x,y,s,prop,angle,*a,**kw):
            backend.check_gc(gc,gc._rgb)
            backend.file.output(Op.gsave,factor,0,0,1,cx*(1-factor),0,Op.concat_matrix)
            try:return orig_method(gc,x,y,s,prop,angle,*a,**kw)
            finally:backend.file.output(Op.grestore)
        backend.draw_text=compressed
        try:return base_draw(t,renderer)
        finally:del backend.draw_text
    raise RuntimeError("Unexpected backend")
Text.draw=fitted_text

def box(fig,x,top,w,h):
    ax=axis(fig,x,fig.hh-top-h,w,h)
    ax.spines[['right','top']].set_visible(False)
    ax.set_axisbelow(True)
    return ax
def toptext(fig,x,top,s,*args,**kwargs):
    return txt(fig,x,fig.hh-top,s,*args,**kwargs)
ink=P['ink_primary']; grey=P['ink_secondary']; grid=P['grid_subtle']; ref=P['nature_grey_ref']; zero=P['zero_line']
red=P['nature_coral_primary']; deep=P['nature_coral_deep']; teal=P['nature_teal_accent']; blue=P['dca_tolerance_lines']['10%']
warm='#FDF2F0'; dark='#374151'; slate=P['nature_slate_blue']
def heading(fig,x,y,letter,title):
    a=toptext(fig,x,y,letter,8.5,True)
    b=toptext(fig,x+4.3,y,title,7.3,True)
    fig.panels.append((a,b))
def label_y(ax,ticks):
    ax.set_yticks(ticks,[f"{x:.2f}" for x in ticks])
    ax.grid(axis='y',lw=.42,color=grid)
def horiz(ax,lim,ticks):
    ax.spines['left'].set_visible(False)
    ax.set_xlim(lim)
    ax.set_xticks(ticks,[f"{x:.2f}" if x!=0 else '0' for x in ticks])
    ax.set_yticks([])
    ax.grid(axis='x',lw=.43,color=grid)
def key(fig,x,y,marker,col,label,fill=None,size=5.7,ms=3.7,line=None):
    def line2(xs,ys,**opts):
        art=mpl.lines.Line2D(np.array(xs)/fig.ww,1.-np.array(ys)/fig.hh,transform=fig.transFigure,clip_on=False,zorder=8,**opts)
        fig.add_artist(art)
    if line is not None:
        line2([x-2.6,x+2.6],[y,y],ls=line,lw=.92,color=col)
    line2([x],[y],marker=marker,ls='none',ms=ms,mfc=fill or col,mec=col,mew=.74)
    toptext(fig,x+(3.45 if line is not None else 1.7),y,label,size,color=grey)
from decimal import Decimal, ROUND_HALF_UP
def num(v,plus=False):
    x=Decimal(str(v)).quantize(Decimal('0.001'),rounding=ROUND_HALF_UP)
    return ('+' if plus and x>0 else '')+str(x).replace('-','−')
def band_string(s):
    return '–'.join(f'{int(x):,}' for x in s.split('-'))


def measure(fig,dpi,letters,vector=None):
    fig.set_dpi(dpi)
    boxes={}; fonts=set(); tags=[]; width,height=np.floor(fig.bbox.size)
    def collect(t,renderer):
        result=fitted_text(t,renderer)
        if t.get_visible() and t.get_text().strip() and t.get_alpha()!=0:
            b=t.get_window_extent(renderer)
            if b.width>0 and b.height>0:
                label=t.get_text()
                boxes[id(t)]=(label,b.expanded(getattr(t,"_compress_x",1),1))
                fonts.add(t.get_fontproperties().get_name())
                if label in list(letters):
                    tags.append((label,t.get_fontsize(),t.get_weight(),mpl.colors.to_hex(t.get_color()).upper()))
        return result
    Text.draw=collect
    try:
        if vector is not None:
            buffer,kind=vector
            width,height=fig.bbox.size
            fig.savefig(buffer,format=kind,dpi=600,facecolor='white',transparent=False)
        else:fig.canvas.draw()
    finally:Text.draw=fitted_text
    outside=[s for s,b in boxes.values() if not (b.x0>=0 and b.y0>=0 and b.x1<=width and b.y1<=height)]
    overlaps=[(s,t) for (s,b),(t,c) in itertools.combinations(boxes.values(),2)
              if min(b.x1,c.x1)>max(b.x0,c.x0) and min(b.y1,c.y1)>max(b.y0,c.y0)]
    require(not outside and not overlaps,'Text bounds '+str(dpi)+' '+str((outside,overlaps))[:850])
    require(fonts=={'Times New Roman'},'Font '+str(fonts))
    require(sorted(a for a,*_ in tags)==list(letters) and all(b==(10 if (fig.hh==182 and a=='d') else 8.5) and c in ('bold',700) and d=='#1A1C22' for a,b,c,d in tags),'Panel letters '+str(tags))
    require(not any(re.search('synergy|super-additive|incident frailty|non-inferior',s,re.I) for s,b in boxes.values()),'Review terminology')
    require(not any(re.search(r'\d·\d|†|Companion 5-cohort|Native pairwise|Dev-selected|Prespecified|Paired n|dev pilot|all ELSA|\(\d+\.\dk\)',s) or re.match(r'^-\d',s) for s,b in boxes.values()),'Decimal or negative sign style')
    require(all(a.get_fontsize()==8.5 and b.get_fontsize()==7.3 and b.get_weight()=='bold' for a,b in fig.panels),'Title style')
    spaces={}
    if hasattr(fig,'validate_graphics'):
        spaces.update(fig.validate_graphics(boxes,dpi))
    if fig.hh==174:
        require(not any(s.strip() in list('abcd') for s,b in boxes.values()),'No separate panel letters')
    if fig.hh==136:
        coords=[(s,b.x0*25.4/dpi,b.x1*25.4/dpi,136-b.y1*25.4/dpi,136-b.y0*25.4/dpi) for s,b in boxes.values()]
        between=[s for s,x0,x1,y0,y1 in coords if y0<78 and y1>69]
        require(not between,'Row corridor [69,78] '+str(between))
        above=max(y1 for s,x0,x1,y0,y1 in coords if y1<=69)
        below=min(y0 for s,x0,x1,y0,y1 in coords if y0>=78)
        spaces=dict(row_corridor_text_count=len(between),row_clearance_mm=round(below-above,4),
            gutter_labels=sorted(set(s for s,x0,x1,y0,y1 in coords if x1>73.5 and x0<90.)))
    return {**spaces,'backend':vector[1] if vector is not None else 'Agg','render_dpi':dpi,'text_objects':len(boxes),'outside':len(outside),'overlap_pairs':len(overlaps)}
def export(fig,stem,labels,**extra):
    print('QC',stem,flush=True)
    labels=''.join(labels)
    actual_mm=fig.get_size_inches()*25.4
    require(np.allclose(actual_mm,[fig.ww,fig.hh],atol=1e-9,rtol=0),'Canvas mm')
    checks=[measure(fig,dp,labels) for dp in (72,300,600)]
    check(True,stem+': zero out-of-canvas and overlapping text pairs at 72, 300 and 600 dpi; panel typography verified')
    outputs={}; geom={}; filedata={}
    for ext,dp in [('png',600),('preview.png',300),('pdf',600),('svg',600)]:
        suffix='_'+ext if ext.startswith('preview') else '.'+ext
        name=stem+suffix
        b=io.BytesIO();fmt=ext.split('.')[-1]
        if fmt=='png':
            fig.set_dpi(dp)
            fig.savefig(b,format=fmt,dpi=dp,facecolor='white',transparent=False)
        else:
            checks.append(measure(fig,72,labels,(b,fmt)))
        filedata[name]=b.getvalue()
        outputs[name]=sha(filedata[name])
        b.seek(0)
        if fmt=='png':
            with Image.open(b) as im:
                im.load()
                dd=im.info['dpi']
                actual=np.array(im.size)*25.4/np.array(dd)
                require(all(abs(d-dp)<.1 for d in dd),'DPI')
                geom[ext]=dict(px=list(im.size),dpi=dp,encoded_dpi=list(dd),actual_mm=np.round(actual,4).tolist())
        if fmt=='pdf':
            with fitz.open(stream=b.getvalue(),filetype='pdf') as doc:
                pg=doc[0]
                actual=np.array([pg.rect.width,pg.rect.height])*25.4/72
                ff=pg.get_fonts()
                require(len(doc)==1 and ff and all(('timesnewroman' in e[3].lower() or (stem=='Figure_1' and 'stix' in e[3].lower())) and 'Type3' not in e[2] for e in ff),'PDF TrueType')
                require(all(doc.extract_font(e[0])[3] for e in ff),'PDF embedded fonts')
                spans=[s for blk in pg.get_text('dict',flags=0)['blocks'] for line in blk['lines'] for s in line['spans'] if s['text'].strip()]
                require(len(spans)>=10 and all(('TimesNewRoman' in s['font'] or (stem=='Figure_1' and 'STIX' in s['font'])) and '†' not in s['text'] for s in spans),'PDF text layer')
                boxes=[(s['text'],fitz.Rect(s['bbox'])) for s in spans]
                collisions=[(s,t) for (s,b),(t,c) in itertools.combinations(boxes,2) if b.intersects(c)]
                require(not collisions,'PDF span overlap '+str(collisions[:8]))
                off=[s['text'] for s in spans if not pg.rect.contains(fitz.Rect(s['bbox']))]
                require(not off,'PDF overflow '+str(off)[:180])
                geom[ext]={'actual_mm':np.round(actual,4).tolist(),'text_spans':len(spans),'text_outside':len(off),'text_overlap':len(collisions),
                    'fonts':[e[3] for e in ff],'embedded':True,'image_objects':len(pg.get_images())}
        if fmt=='svg':
            root=XML.fromstring(b.getvalue())
            actual=np.array([float(root.attrib[k].removesuffix('pt')) for k in ('width','height')])*25.4/72
            texts=root.findall('.//{http://www.w3.org/2000/svg}text')
            require(len(texts)>=10 and all(('Times New Roman' in str(x.attrib) or (stem=='Figure_1' and 'STIX' in XML.tostring(x,encoding='unicode'))) and '†' not in ''.join(x.itertext()) for x in texts),'SVG live Times New Roman')
            geom[ext]={'actual_mm':np.round(actual,4).tolist(),'editable_text_elements':len(texts)}
        require(all(np.abs(actual-[fig.ww,fig.hh])<=(.1 if fmt=="png" else .0001)),'Physical size')
    check(len(set(c['text_objects'] for c in checks))==1 and checks[0]['text_objects']==geom['svg']['editable_text_elements'],stem+': same number of visible text objects in all renderers')
    check(True,stem+': physical dimensions, PNG metadata and PDF/SVG editable text verified')
    PAYLOADS.update(filedata)
    REPORTS.append(dict(filename=stem+'.png',width_mm=round(float(actual_mm[0]),7),height_mm=round(float(actual_mm[1]),7),font='Times New Roman',dpi=600,png_dpi=600,preview_dpi=300,
        text_outside_canvas_count=sum(c['outside'] for c in checks),text_collision_count=sum(c['overlap_pairs'] for c in checks),panel_labels=list(labels),decimal_style='.',render_checks=checks,
        files_sha256=outputs,formats=geom,details=native(extra)))
    plt.close(fig)

def output_folder():
    root=OUT
    if any((root/'main_figures').glob('*.png')) or any((root/'supplementary_figures').glob('*.png')):
        root=root/('repeat_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        root.mkdir()
    return root
def commit(root):
    for name,payload in PAYLOADS.items():
        name=Path('supplementary_figures' if name.startswith('Supplementary') else 'main_figures')/name
        (root/name).parent.mkdir(exist_ok=True)
        with (root/name).open('xb') as h:h.write(payload)
        require(sha((root/name).read_bytes())==sha(payload),'Write verification '+str(name))
def register(stem,build):
    f,info=build()
    labels={'Figure_1':'','Figure_2':'abcd','Figure_5':'abcd',**{'Supplementary_Fig_'+str(i):('ab' if i<=4 else 'abc') for i in range(1,8)}}.get(stem,'')
    export(f,stem,labels,**info)
def standalone(stem,build):
    register(stem,build)
    root=output_folder()
    commit(root)
    print('Verified',stem,root)
