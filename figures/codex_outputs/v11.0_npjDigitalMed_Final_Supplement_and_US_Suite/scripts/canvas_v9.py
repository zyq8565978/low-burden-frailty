"""Millimetre drawing surface. Every visible path is included in geometry tests."""
from pathlib import Path
import os,sys,hashlib,json,re,io,tempfile,atexit,itertools,math
sys.dont_write_bytecode=True
SD=Path(__file__).resolve().parent
OUT=SD.parent
WB=OUT.parent.parent
def offline(event,arguments):
    if event.startswith('socket.') and event!='socket.__new__': raise PermissionError('Offline only')
sys.addaudithook(offline)
tmp=tempfile.TemporaryDirectory(prefix='.render_',dir=OUT)
atexit.register(tmp.cleanup)
tempfile.tempdir=tmp.name
os.environ.update(MPLCONFIGDIR=tmp.name,MPLBACKEND='Agg',TEMP=tmp.name,TMP=tmp.name,TMPDIR=tmp.name,
    PYTHONDONTWRITEBYTECODE='1',SOURCE_DATE_EPOCH='1797465600',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,FancyBboxPatch,Polygon,Circle
from matplotlib.transforms import Affine2D,Bbox
from matplotlib.text import Text
from matplotlib.path import Path as MPath
from PIL import Image,ImageChops
import pymupdf as fitz
from xml.etree import ElementTree as ET
W,H=183.,188.
WHITE,INK,SLATE,LINE,BORDER='#FFFFFF','#111827','#475569','#94A3B8','#CBD5E1'
NAVY,RUST,FAINT,MED='#1F4E78','#B44B3A','#D6E3F0','#9BB5CE'
BAND,NAV,NAVEDGE,CARD,HEAD='#F6F8FB','#DCE6F2','#9FB1C6','#B8C7D9','#E3ECF6'
ALLOWED={WHITE,INK,SLATE,LINE,BORDER,NAVY,RUST,FAINT,MED,BAND,NAV,NAVEDGE,CARD,HEAD}
PT=25.4/72
mpl.rcdefaults()
mpl.rcParams.update({'font.family':'Times New Roman','font.serif':['Times New Roman'],'mathtext.fontset':'stix',
    'mathtext.fallback':None,'text.hinting':'none','text.color':INK,'text.parse_math':True,
    'figure.facecolor':WHITE,'savefig.facecolor':WHITE,'savefig.transparent':False,
    'axes.grid':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'LQR-v9-editorial',
    'figure.autolayout':False,'figure.constrained_layout.use':False,'savefig.bbox':None})
def need(value,msg):
    if not value:raise ValueError(str(msg))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf8')
def rgb(c):return mpl.colors.to_hex(c).upper()
FONTS={}
for weight,style,name in [('normal','normal','times.ttf'),('bold','normal','timesbd.ttf'),('normal','italic','timesi.ttf'),('bold','italic','timesbi.ttf')]:
    path=Path(fm.findfont(fm.FontProperties(family='Times New Roman',weight=weight,style=style),fallback_to_default=False))
    need(path.resolve()==Path('C:/Windows/Fonts',name).resolve(),'Windows Times New Roman '+name)
    FONTS[name]=digest(path)
BANDS=[(3.,65.,'Cohorts and measurements'),(69.,129.,'In-context learning & valuation'),(133.,185.,'Validation & clinical utility')]
GROUPS=[[(14.,63.,'Five cohorts · 18 countries & China'),(66.5,126.5,'Harmonized response behaviours across waves'),(130.,180.,'Predictors and frailty endpoint')],
        [(14.,63.,'Psychometric & longitudinal encoding'),(66.5,126.5,'Cross-national TabPFN architecture'),(130.,180.,'Cooperative game-theoretic valuation')],
        [(14.,86.,'Concurrent and longitudinal validation design'),(89.5,180.,'Individual scoring, calibration and reassessment triage')]]
class Canvas:
    def __init__(self):
        self.fig=plt.figure(figsize=(W/25.4,H/25.4),dpi=300,facecolor=WHITE)
        self.tr=Affine2D().scale(1/W,-1/H).translate(0,1)+self.fig.transFigure
        self.paths=[];self.labels=[];self.roles={};self.arrows=[];self.records={};self.owners={}
        self.scope='layout'
        self.cards={};self.planes=[]
        self.renderer=self.fig.canvas.get_renderer()
        self.skeleton()
    def graph(self,obj,path,sw,role,z,solid=False):
        ident=role or ('art_'+str(len(self.paths)+1))
        need(ident not in self.roles,'Duplicate object '+ident)
        obj.set_gid(ident);self.roles[ident]=obj
        obj.set_transform(self.tr);obj.set_clip_on(False);obj.set_zorder(z)
        self.fig.add_artist(obj)
        self.paths.append((ident,path,sw,solid))
        return obj
    def rect(self,x,y,w,h,fill=WHITE,edge=None,lw=.5,r=0,tag=None,z=1):
        need(w>0 and h>0 and fill in (ALLOWED|{None}) and edge in (ALLOWED|{None}),('box',w,h,fill,edge))
        style=dict(facecolor=fill or 'none',edgecolor=edge or 'none',linewidth=(lw if edge else 0),joinstyle='round')
        a=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',**style) if r else Rectangle((x,y),w,h,**style)
        return self.graph(a,a.get_path().transformed(a.get_patch_transform()),lw if edge else 0,tag,z)
    def line(self,points,c=LINE,lw=.45,ls='-',tag=None,z=2):
        need(c in ALLOWED,'Line ink')
        a=Line2D(*zip(*points),color=c,lw=lw,ls=ls,solid_capstyle='butt',dash_capstyle='butt',solid_joinstyle='round')
        return self.graph(a,a.get_path(),lw,tag,z)
    def h(self,x,x1,y,c=LINE,lw=.45,**kw):
        return self.line([(x,y),(x1,y)],c,lw,**kw)
    def v(self,x,y,y1,c=LINE,lw=.45,**kw):
        return self.line([(x,y),(x,y1)],c,lw,**kw)
    def dot(self,x,y,r,fc=NAVY,ec=None,lw=.55,tag=None,z=4):
        need(fc in ALLOWED and ec in (ALLOWED|{None}),'Dot ink')
        a=Circle((x,y),r,fc=fc,ec=ec or 'none',lw=lw if ec else 0)
        return self.graph(a,a.get_path().transformed(a.get_patch_transform()),lw if ec else 0,tag,z,True)
    def polygon(self,pts,c,tag=None,z=3):
        need(c in ALLOWED,'Shape ink')
        a=Polygon(pts,closed=True,fc=c,ec='none',lw=0)
        return self.graph(a,a.get_path().transformed(a.get_patch_transform()),0,tag,z,True)
    def arrow(self,pts,c=SLATE,lw=.6,both=False):
        p=np.array(pts,dtype=float)
        d=np.abs(np.diff(p,axis=0))
        need(np.all(np.min(d,axis=1)<1e-10) and .6<=lw<=.7 and c in (NAVY,SLATE,INK),'Orthogonal connector')
        self.arrows.append(dict(points=p.tolist(),width_pt=lw,head_mm=.95,colour=c,both=both))
        for j in ([-1,0] if both else [-1]):
            d=p[j]-p[-2 if j==-1 else 1]
            need(np.linalg.norm(d)>=.98,'Connector length '+repr(pts))
            u=d/np.linalg.norm(d);tip=p[j].copy()
            v=np.array([-u[1],u[0]])*.38
            self.polygon([tip,tip-.95*u+v,tip-.95*u-v],c,'arrowhead_'+str(len(self.arrows))+('_start' if j==0 else ''))
            p[j]=tip-.76*u
        return self.line(p,c,lw,tag='connector_'+str(len(self.arrows)))
    def t(self,x,y,s,pt=6,b=False,col=INK,ha='center',mw=None,it=False,rot=0,mh=None,tag=None):
        need(isinstance(s,str) and s and col in ALLOWED,'Text')
        art=self.fig.text(x/W,1-y/H,s,va='center',ha=ha,fontsize=pt,color=col,rotation=rot,
                 fontfamily='Times New Roman',fontweight='bold' if b else 'normal',
                 fontstyle='italic' if it else 'normal',parse_math='$' in s,clip_on=False,zorder=8)
        a=tag or 'label_'+str(len(self.labels)+1);art.set_gid(a)
        if mw or mh:
            for _ in range(7):
                bb=art.get_window_extent(self.renderer)
                wi,he=np.array([bb.width,bb.height])*25.4/self.fig.dpi
                scale=min((mw/wi if mw else 1),(mh/he if mh else 1))
                if scale>=.9999:break
                art.set_fontsize(np.floor(art.get_fontsize()*scale*99.9)/100)
        self.labels.append(art);self.owners[id(art)]=self.scope
        return art
    def skeleton(self):
        for i,((y,y1,name),row) in enumerate(zip(BANDS,GROUPS),1):
            self.rect(1.6,y,179.8,y1-y,BAND,BORDER,.55,1.6,'band_'+str(i),0)
            a=y+1.05;bottom=y1-1.05
            self.rect(2.65,a,8.88,bottom-a,NAV,NAVEDGE,.55,1.13,'navigation_'+str(i),.2)
            self.t(7.09,(y+y1)/2,name,8.6,True,rot=90,tag=f'stage_{i}')
            for j,(x,x1,title) in enumerate(row,1):
                key=f'{i}_{j}'
                self.cards[key]=[x,a,x1,bottom]
                self.rect(x,a,x1-x,bottom-a,WHITE,tag='paper_'+key,z=.22)
                self.rect(x,a,x1-x,6.2,HEAD,tag='header_'+key,z=.28)
                self.h(x,x1,a+6.2,CARD,.55,tag='head_rule_'+key)
                self.rect(x,a,x1-x,bottom-a,None,CARD,.55,tag='outline_'+key,z=.55)
                crown=key=='2_2'
                if crown:self.rect(x,a,x1-x,1.35,NAVY,tag='crown_'+key,z=.65)
                self.t((x+x1)/2,a+3.1+(.675 if crown else 0),title,7.28,True,mw=x1-x-2.65,tag='heading_'+key)
                if j<len(row):self.arrow([(x1+.33,(y+y1)/2),(row[j][0]-.33,(y+y1)/2)])
            if i<3:
                for x in (38.5,96.5,155.):
                    self.arrow([(x,y1+.22),(x,y1+3.78)],SLATE)
    def card(self,k):
        need(k in self.cards,k)
        self.scope=k
