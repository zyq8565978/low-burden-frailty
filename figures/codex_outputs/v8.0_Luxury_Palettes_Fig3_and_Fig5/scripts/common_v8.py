from pathlib import Path
import os, sys, io, hashlib, json, re, collections, datetime, itertools, platform
sys.dont_write_bytecode=True
def no_net(event,args):
    if event.startswith("socket.") and event not in {"socket.__new__"}:
        raise PermissionError("Offline figures")
sys.addaudithook(no_net)
os.environ.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",SOURCE_DATE_EPOCH="1797465600")
from palettes_v8 import *
import tempfile, atexit
_OUT=Path(__file__).resolve().parents[1]
_mpl_dir=tempfile.TemporaryDirectory(prefix='.mpl_',dir=_OUT)
atexit.register(_mpl_dir.cleanup)
os.environ.update(MPLCONFIGDIR=_mpl_dir.name,TMPDIR=_mpl_dir.name,TMP=_mpl_dir.name,TEMP=_mpl_dir.name)
tempfile.tempdir=_mpl_dir.name
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.text import Text
import pymupdf as fitz
from PIL import Image
import xml.etree.ElementTree as XML
TRACK="V8_Luxury_Palettes"
work_order_sha256="f46d35183a50546dc4c02f21a837f991c407b9c7e8719486a59ce7b7b383ac4d"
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
control_file(BASE/'Codex_工程书_v8.0_锁定图3Style1与图5Clean2_三大顶刊去红绿高级配色对比版.md',work_order_sha256)
pins={}
pins.update(json.loads(control_file(Path(__file__).parent/'input_pins.json','3946cc898027c4495d72581e17f652d215b8dff61ed562c2c6c8b6f13ac3b555').decode('utf8')))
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
mpl.rcParams['axes.prop_cycle']=mpl.cycler(color=[HERO,ACCENT,BASELINE,INK])
mpl.rcParams['lines.color']=INK
mpl.rcParams['patch.facecolor']=HERO
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'mathtext.fontset':'stix','font.size':6.2,'axes.labelsize':7.,'axes.unicode_minus':True,
    'axes.linewidth':.5,'text.color':INK,'axes.labelcolor':INK,
    'axes.edgecolor':INK,'xtick.color':INK,'ytick.color':INK,
    'xtick.labelsize':6.2,'ytick.labelsize':6.2,'xtick.major.width':.48,'ytick.major.width':.48,
    'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':2,'ytick.major.pad':2,
    'text.parse_math':False,'text.hinting':'none','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'svg.hashsalt':'LQR_FI_T1_2026_'+TRACK,'savefig.bbox':None,'savefig.facecolor':'white','figure.facecolor':'white',
    'figure.autolayout':False,'figure.constrained_layout.use':False,'hatch.linewidth':.38,'legend.fontsize':6.4})
mpl.rcParams.update({'axes.grid':False,'axes.spines.right':False,'axes.spines.top':False,
 'axes.linewidth':.55, 'axes.facecolor':'#FFFFFF','figure.facecolor':'#FFFFFF',
 'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.major.width':.5,'ytick.major.width':.5,
 'xtick.direction':'out','ytick.direction':'out','patch.edgecolor':'none'})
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


fitted_text=Text.draw
def box(fig,x,top,w,h):
    ax=axis(fig,x,fig.hh-top-h,w,h)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(False)
    ax.set_axisbelow(True)
    return ax
def toptext(fig,x,top,s,*args,**kwargs):
    return txt(fig,x,fig.hh-top,s,*args,**kwargs)
grey=INK
def heading(fig,x,y,letter,title,size=7.3):
    a=toptext(fig,x,y,letter,8.5,True)
    b=toptext(fig,x+4.3,y,title,size,True)
    fig.panels.append((a,b))
def label_y(ax,ticks):
    ax.set_yticks(ticks,[f"{x:.2f}" for x in ticks])
    ax.grid(False)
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


def has_area_overlap(a,b):
    # Separating axis test on the four edges of both oriented text rectangles.
    for p in (a,b):
        for edge in np.roll(p,-1,axis=0)-p:
            n=np.array([-edge[1],edge[0]])
            if not np.any(n):continue
            x=a@n; y=b@n
            if x.max()<=y.min() or y.max()<=x.min():return False
    return True

def text_polygon(t,b,renderer):
    if t.get_rotation()%90==0:return np.array(b.corners())[[0,1,3,2]]
    from copy import copy
    clone=copy(t)
    clone._rotation=0.
    local=clone._get_layout(renderer)[0]
    dx=local.width*.5;dy=local.height*.5
    angle=np.deg2rad(t.get_rotation());co=np.cos(angle);si=np.sin(angle)
    offset=np.array([[-dx,-dy],[dx,-dy],[dx,dy],[-dx,dy]])@np.array([[co,si],[-si,co]])
    assert np.max(np.abs(np.ptp(offset,axis=0)-[b.width,b.height]))<.001
    return offset+[(b.x0+b.x1)/2,(b.y0+b.y1)/2]

def pdf_overlap(pg):
    items=[]
    for block in pg.get_text('dict',flags=0)['blocks']:
        for line in block.get('lines',[]):
            for s in line['spans']:
                if not s['text'].strip():continue
                r=fitz.Rect(s['bbox'])
                if min(map(abs,line['dir']))<1e-6:
                    p=[r.tl,r.tr,r.br,r.bl]
                else:
                    q=fitz.recover_quad(line['dir'],s)
                    p=[q.ul,q.ur,q.lr,q.ll]
                items.append((s['text'],r,np.array([[point.x,point.y] for point in p])))
    return [(s,t) for (s,b,p),(t,c,q) in itertools.combinations(items,2) if b.intersects(c) and has_area_overlap(p,q)]

def measure(fig,dpi,letters,vector=None):
    fig.set_dpi(dpi)
    boxes={}; polygons={}; fonts=set(); tags=[]; width,height=np.floor(fig.bbox.size)
    def collect(t,renderer):
        result=fitted_text(t,renderer)
        if t.get_visible() and t.get_text().strip() and t.get_alpha()!=0:
            b=t.get_window_extent(renderer)
            if b.width>0 and b.height>0:
                label=t.get_text()
                boxes[id(t)]=(label,b.expanded(getattr(t,"_compress_x",1),1))
                polygons[id(t)]=text_polygon(t,boxes[id(t)][1],renderer)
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
    overlaps=[(s,t) for (i,(s,b)),(j,(t,c)) in itertools.combinations(boxes.items(),2)
              if min(b.x1,c.x1)>max(b.x0,c.x0) and min(b.y1,c.y1)>max(b.y0,c.y0) and has_area_overlap(polygons[i],polygons[j])]
    require(not outside and not overlaps,'Text bounds '+str(dpi)+' '+str((outside,overlaps))[:850])
    require(fonts=={'Times New Roman'},'Font '+str(fonts))
    require(sorted(a for a,*_ in tags)==list(letters) and all(b==8.5 and c in ('bold',700) and d==INK for a,b,c,d in tags),'Panel letters '+str(tags))
    require(not any(re.search('synergy|super-additive|incident frailty|non-inferior',s,re.I) for s,b in boxes.values()),'Review terminology')
    require(not any(re.search(r'\d·\d|†|Companion 5-cohort|Native pairwise|Dev-selected|Prespecified|Paired n|dev pilot|all ELSA|\(\d+\.\dk\)',s) or re.match(r'^-\d',s) for s,b in boxes.values()),'Decimal or negative sign style')
    require(all(a.get_fontsize()==8.5 and 6.5<=b.get_fontsize()<=7.3 and b.get_weight()=='bold' for a,b in fig.panels),'Title style')
    spaces={}
    if hasattr(fig,'validate_graphics'):
        spaces.update(fig.validate_graphics(boxes,dpi))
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
                require(len(doc)==1 and ff and all('timesnewroman' in e[3].lower() and 'Type3' not in e[2] for e in ff),'PDF TrueType')
                require(all(doc.extract_font(e[0])[3] for e in ff),'PDF embedded fonts')
                spans=[s for blk in pg.get_text('dict',flags=0)['blocks'] for line in blk['lines'] for s in line['spans'] if s['text'].strip()]
                require(len(spans)>=10 and all('TimesNewRoman' in s['font'] and '†' not in s['text'] for s in spans),'PDF text layer')
                boxes=[(s['text'],fitz.Rect(s['bbox'])) for s in spans]
                collisions=pdf_overlap(pg)
                require(not collisions,'PDF span overlap '+str(collisions[:8]))
                off=[s['text'] for s in spans if not pg.rect.contains(fitz.Rect(s['bbox']))]
                require(not off,'PDF overflow '+str(off)[:180])
                geom[ext]={'actual_mm':np.round(actual,4).tolist(),'text_spans':len(spans),'text_outside':len(off),'text_overlap':len(collisions),
                    'fonts':[e[3] for e in ff],'embedded':True,'image_objects':len(pg.get_images())}
        if fmt=='svg':
            root=XML.fromstring(b.getvalue())
            actual=np.array([float(root.attrib[k].removesuffix('pt')) for k in ('width','height')])*25.4/72
            texts=root.findall('.//{http://www.w3.org/2000/svg}text')
            require(len(texts)>=10 and all('Times New Roman' in str(x.attrib) and '†' not in ''.join(x.itertext()) for x in texts),'SVG live Times New Roman')
            geom[ext]={'actual_mm':np.round(actual,4).tolist(),'editable_text_elements':len(texts)}
        require(all(np.abs(actual-[fig.ww,fig.hh])<=(.1 if fmt=="png" else .0001)),'Physical size')
    check(len(set(c['text_objects'] for c in checks))==1 and checks[0]['text_objects']==geom['svg']['editable_text_elements'],stem+': same number of visible text objects in all renderers')
    check(True,stem+': physical dimensions, PNG metadata and PDF/SVG editable text verified')
    PAYLOADS.update(filedata)
    REPORTS.append(dict(filename=stem+'.png',width_mm=round(float(actual_mm[0]),7),height_mm=round(float(actual_mm[1]),7),font='Times New Roman',dpi=600,png_dpi=600,preview_dpi=300,
        text_outside_canvas_count=sum(c['outside'] for c in checks),text_collision_count=sum(c['overlap_pairs'] for c in checks),panel_labels=list(labels),decimal_style='.',render_checks=checks,
        files_sha256=outputs,formats=geom,details=native(extra)))
    plt.close(fig)


def apply_palette(name):
    globals().update(PALETTES[name])
    globals()['grey']=INK
    mpl.rcParams.update({'axes.prop_cycle':mpl.cycler(color=[HERO,ACCENT,BASELINE,INK]),
        'lines.color':INK,'patch.facecolor':HERO, 'text.color':INK,'axes.labelcolor':INK,
        'axes.edgecolor':INK,'xtick.color':INK,'ytick.color':INK})
