"""Regenerate all five supplementary figures offline. Run python -B -I -X utf8 scripts/sfig.py."""
import sys,os,tempfile,json,itertools,io,hashlib,re,atexit,warnings
from pathlib import Path
sys.dont_write_bytecode=True
def offline(event,args):
    if event.startswith("socket.") and event!="socket.__new__":raise PermissionError(event)
sys.addaudithook(offline)
SD=Path(__file__).resolve().parent
OUT=SD.parent
W=OUT.parent.parent
D=W/'data'
S=D/'Supplementary_Suite'
F=D/'Fig3_4_T1_CHARLS'
SU=OUT/'supplementary_figures'
assert OUT.name.startswith('v11.0_npjDigitalMed')
SU.mkdir(exist_ok=True)
tmp=tempfile.TemporaryDirectory(dir=OUT,prefix='.sfig_')
atexit.register(tmp.cleanup)
tempfile.tempdir=tmp.name
os.environ.update(MPLCONFIGDIR=tmp.name,TMP=tmp.name,TEMP=tmp.name,TMPDIR=tmp.name,MPLBACKEND='Agg',SOURCE_DATE_EPOCH='1797465600')
import numpy as np,pandas as pd,matplotlib as mpl,matplotlib.pyplot as plt,matplotlib.font_manager as fm
from matplotlib.patches import Rectangle,Circle,Polygon
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from matplotlib.path import Path as MPath
from PIL import Image,ImageChops
import pymupdf as fitz
from xml.etree import ElementTree as ET
FONT='Times New Roman'
K='#141923';G='#4A5568';L='#94A3B8';I='#5E3C88';B='#336B9B';N='#265580';P='#EFEAF6';V='#EAF1F7';A='#B87A28';WH='#FFFFFF'
PT=25.4/72
mpl.rcdefaults()
mpl.rcParams.update({'font.family':FONT,'font.serif':[FONT],'mathtext.fontset':'stix','text.hinting':'none','svg.fonttype':'none',
    'svg.hashsalt':'LQR_npj11','pdf.fonttype':42,'figure.facecolor':WH,'savefig.facecolor':WH,'axes.grid':False,
    'savefig.bbox':None,'figure.autolayout':False,'hatch.linewidth':.34,'lines.solid_capstyle':'butt','lines.dash_capstyle':'butt'})
warnings.filterwarnings('error',message='.*[Gg]lyph.*missing.*')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
fonts={}
for weight,n in [('normal','times.ttf'),('bold','timesbd.ttf')]:
    path=Path(fm.findfont(fm.FontProperties(family=FONT,weight=weight),fallback_to_default=False))
    assert path.resolve()==Path('C:/Windows/Fonts',n).resolve()
    fonts[n]=digest(path)
uses={}
def source(p):
    assert p.resolve().is_relative_to(D.resolve()) and p.suffix in ('.csv','.xlsx','.json')
    key=p.relative_to(D).as_posix()
    if key in uses:assert digest(p)==uses[key]
    uses[key]=digest(p)
    return p
def csv(p):return pd.read_csv(source(p),encoding='utf-8-sig',keep_default_na=False)
def norm(s):return s.replace('-','−')
def scale(lo,hi,a,b):return lambda x:a+(np.asarray(x)-lo)*(b-a)/(hi-lo)
def cmap(colors):return LinearSegmentedColormap.from_list('tonal',colors,N=512)
def number(v):return '0' if not v else norm(f'{v:g}')
def one(d,**kw):
    for k,v in kw.items():d=d[d[k]==v]
    assert len(d)==1,(len(d),kw)
    return d.iloc[0]
CS=['HRS','ELSA','SHARE','MHAS']
Q=['mdistance','extreme','logresvar','asinmiss','lz','u3','gnorm']
labels=['Aberrant response','Extreme response','Response inconsistency','Item non-response','Person-fit (lz)','Person-fit (U3)','Guttman errors']
panels=['Affect','Somatic','Person · calibrated']
ns=[3583,3586,3589]
QK=S/'13_第一阶段七项_最终放行'
class Page:
    def __init__(self,n,h):
        self.n=n; self.h=h
        self.fig=plt.figure(figsize=(183/25.4,h/25.4),dpi=300)
        self.ax=self.fig.add_axes((0,0,1,1))
        self.ax.set(xlim=(0,183),ylim=(h,0));self.ax.set_axis_off()
        self.stroke=[];self.objects=[];self.obstacles=[];self.data={}
    def t(self,x,y,s,f=7.7,b=False,a='center',c=K,r=0):
        obj=self.ax.text(x,y,str(s),fontsize=f,color=c,va='center',ha=a,fontweight='bold' if b else 'normal',
             rotation=r,clip_on=False,zorder=9,fontfamily=FONT,parse_math=False,linespacing=1.06)
        self.objects.append(obj)
        return obj
    def panel(self,x,y,k,title):
        self.t(x,y,k,10.5,True,'left')
        self.t(x+5.2,y+.1,title,8.65,True,'left')
    def line(self,x,y,X,Y,c=G,l=.65,ls='-',z=2):
        self.path([x,X],[y,Y],c,l,ls,z)
    def path(self,x,y,c=G,l=.65,ls='-',z=2):
        self.ax.plot(x,y,color=c,lw=l,ls=ls,clip_on=False,zorder=z)
        self.stroke.append((MPath(np.c_[x,y]),l*PT/2))
    def rect(self,x,y,w,h,c,edge='none',lw=0,hat=None,z=2,border=True):
        a=Rectangle((x,y),w,h,facecolor=c,edgecolor=edge,lw=lw,hatch=hat,clip_on=False,zorder=z)
        self.ax.add_patch(a)
        if border:self.stroke.append((a.get_path().transformed(a.get_patch_transform()),lw*PT/2))
        assert x>0 and y>0 and x+w<183 and y+h<self.h
    def mark(self,x,y,c=I,m='o',r=.78,hollow=False,edge=WH,z=5):
        assert x-r>0 and x+r<183 and y-r>0 and y+r<self.h
        x,y=float(x),float(y)
        if m=='o':a=Circle((x,y),r)
        elif m=='s':a=Rectangle((x-r,y-r),2*r,2*r)
        elif m=='D':a=Polygon([(x-r,y),(x,y-r*1.23),(x+r,y),(x,y+r*1.23)])
        elif m=='^':a=Polygon([(x-r*1.1,y+.87*r),(x,y-1.15*r),(x+r*1.1,y+.87*r)])
        elif m=='v':a=Polygon([(x-r*1.1,y-.87*r),(x,y+1.15*r),(x+r*1.1,y-.87*r)])
        else:raise ValueError(m)
        a.set(facecolor=WH if hollow else c,edgecolor=c if hollow else edge,linewidth=.8 if hollow else .38,zorder=z,clip_on=False)
        self.ax.add_patch(a)
        self.obstacles.append(a.get_path().transformed(a.get_patch_transform()).get_extents().padded(.14))
    def key(self,x,y,title,c,m='o',hollow=False,ls=None):
        if ls:self.line(x-2.5,y,x+2.5,y,c,.95,ls)
        self.mark(x,y,c,m,.8,hollow)
        self.t(x+(3.5 if ls else 1.95),y,title,7.55,False,'left')
    def xrange(self,x,X,y,lim,vals,lab,fmt=number):
        xp=scale(*lim,x,X)
        self.line(x,y,X,y)
        for v in vals:
            xx=xp(v);self.line(xx,y,xx,y+1)
            self.t(xx,y+3.45,fmt(v),7.6)
        if lab:self.t((x+X)/2,y+8.7,lab,8.5)
        return xp
    def yrange(self,x,t,y,lim,vals,lab,fmt=number,offset=10.2):
        yp=scale(*lim,y,t)
        self.line(x,y,x,t)
        for v in vals:
            yy=yp(v);self.line(x-1,yy,x,yy)
            self.t(x-1.9,yy,fmt(v),7.6,False,'right')
        if lab:self.t(x-offset,(t+y)/2,lab,8.5,r=90)
        return yp
    def whisk(self,x,y,row,col,m='o',hollow=False):
        l,h=x(row.lower95),x(row.upper95)
        assert l<x(row.estimate)<h
        self.line(l,y,h,y,col,.87)
        for a in (l,h):self.line(a,y-.68,a,y+.68,col,.7)
        self.mark(x(row.estimate),y,col,m,.95,hollow)
    def audit(self,boxes,name):
        bad=[];cross=[];crop=[]
        assert len(boxes)==len(self.objects)
        for (p,s),(q,t) in itertools.combinations(boxes,2):
            if p.overlaps(q):bad.append((s,t))
        canvas=Bbox.from_extents(0,0,183,self.h)
        for path,r in self.stroke:
            bb=path.get_extents().padded(r+.01)
            if not (canvas.contains(*bb.min) and canvas.contains(*bb.max)):crop.append(bb.bounds)
            for b,s in boxes:
                if bb.overlaps(b) and path.intersects_bbox(b.padded(r+.01),filled=False):cross.append((s,list(bb.bounds)))
        for b,s in boxes:
            if not (canvas.contains(*b.min) and canvas.contains(*b.max)):crop.append(s)
            for ob in self.obstacles:
                if b.overlaps(ob):cross.append((s,'marker'))
        if bad or cross or crop:raise ValueError((self.n,name,bad[:12],cross[:10],crop[:10]))
        return dict(backend=name,text_count=len(boxes),text_pairs=len(boxes)*(len(boxes)-1)//2,
             text_path_tests=len(boxes)*len(self.stroke),text_marker_tests=len(boxes)*len(self.obstacles),
             overlap_count=len(bad)+len(cross),outside_count=len(crop))
    def render(self,fmt,dpi):
        self.fig.set_dpi(dpi)
        boxes=[];orig=Text.draw
        def capture(o,renderer):
            result=orig(o,renderer)
            if o in self.objects:
                b=o.get_window_extent(renderer); sx=183/self.fig.bbox.width;sy=self.h/self.fig.bbox.height
                boxes.append((Bbox.from_extents(b.x0*sx,self.h-b.y1*sy,b.x1*sx,self.h-b.y0*sy),o.get_text()))
                assert o.get_fontproperties().get_name()==FONT
            return result
        Text.draw=capture
        raw=io.BytesIO()
        try:
            if fmt is None:self.fig.canvas.draw()
            else:self.fig.savefig(raw,dpi=dpi if fmt=='png' else 600,format=fmt,transparent=False)
        finally:Text.draw=orig
        q=self.audit(boxes,(fmt or 'agg')+'_'+str(dpi))
        return raw.getvalue(),q
    def save(self):
        checks=[];files={};base='Supplementary_Fig_'+str(self.n)
        for f,dpi,suffix in [(None,72,None),('png',300,'_preview.png'),('pdf',72,'.pdf'),('svg',72,'.svg'),('png',600,'.png')]:
            raw,q=self.render(f,dpi)
            if f=='png':
                with Image.open(io.BytesIO(raw)) as im:
                    assert max(abs(np.array(im.info['dpi'])-dpi))<.1 and max(abs(np.array(im.size)*25.4/dpi-[183,self.h]))<.09
                    bb=ImageChops.difference(im.convert('RGB'),Image.new('RGB',im.size,WH)).getbbox()
                    assert bb and min(*bb[:2],im.width-bb[2],im.height-bb[3])>0
                    q.update(size=im.size,ink_bbox=bb,dpi=dpi)
            if f=='pdf':
                with fitz.open(stream=raw,filetype='pdf') as doc:
                    pg=doc[0];assert len(doc)==1 and max(abs(np.array([pg.rect.width,pg.rect.height])*PT-[183,self.h]))<.001
                    fonts=pg.get_fonts()
                    assert fonts and all(k[3].split('+')[-1].startswith('TimesNewRoman') and k[1]=='ttf' and doc.extract_font(k[0])[3] for k in fonts)
                    trace=pg.get_texttrace()
                    assert all(pg.rect.contains(fitz.Rect(t['bbox'])) for t in trace)
                    assert not re.search(r'behaviour|prioritisation|ageing|labelled|\b(BD|BR|BDR|T1|A4|C9|G18|mdistance)\b',pg.get_text(),re.I)
                    q.update(embedded=[k[3] for k in fonts],bitmap_layers=len(pg.get_images()),page_width_mm=pg.rect.width*PT)
            if f=='svg':
                tree=ET.fromstring(raw);texts=tree.findall('.//{*}text')
                assert len(texts)>=len(self.objects) and all(FONT in x.get('style','') for x in texts)
                q.update(text_elements=len(texts))
            if f:files[base+suffix]=raw
            checks.append(q)
        plt.close(self.fig)
        for k,v in files.items():(SU/k).write_bytes(v)
        print(base,'PASS',self.h,len(self.objects),flush=True)
        return dict(dimensions_mm=[183,self.h],checks=checks,data=self.data,files={k:digest(SU/k) for k in files})

def fig1():
    p=Page(1,102)
    d=csv(S/'10_T1主模型/S2_four_original_databases.csv')
    d=d[(d.candidate=='new / T1')&(d.layer=='equal_questionnaire_raw')]
    assert len(d)==20 and d.valid.eq(1000).all()
    p.panel(2,5,'a','Training cohorts')
    p.key(17.5,12.3,'Model II',I);p.key(39.5,12.3,'Model I',B,'s')
    x=p.xrange(15.5,56,78,(.525,.84),[.55,.60,.65,.70,.75,.80],'External AUROC',lambda a:f'{a:.2f}')
    p.line(15.5,18,15.5,78)
    for i,(key,txt) in enumerate(zip([*CS,'mean_single','pooled'],[*CS,'Mean','Joint'])):
        y=23+9.9*i
        p.t(13.7,y,txt,7.65,i>=4,'right')
        for j,model in enumerate(['BDR','BR']):
            r=one(d,input=model,quantity=key)
            p.whisk(x,y+(-1.65 if not j else 1.65),r,[I,B][j],['o','s'][j])
    pairing={}
    for j,model in enumerate(['BDR','BR']):
        pooled,mean,gain=[one(d,input=model,quantity=k) for k in ['pooled','mean_single','delta']]
        nums=[float(v) for v in (pooled.estimate,mean.estimate,gain.estimate,gain.lower95,gain.upper95)]
        assert nums==[[.814,.775,.038,.034,.042],[.760,.682,.077,.070,.085]][j]
        pairing[['II','I'][j]]=nums
    d=csv(S/'extra_verified/G20_matched_complexity_quality_AUROC.csv')
    rho=csv(S/'extra_verified/G20_descriptive_rank_correlations.csv')
    assert len(d)==37 and d.source.value_counts().to_dict()=={'HRS':13,'SHARE':24}
    assert not d.duplicated(['source','site','form','language']).any()
    stats={}
    for j,(title,field,xlab) in enumerate([('Linguistic complexity','complexity_percentile','Linguistic complexity percentile'),('Psychometric quality','quality_percentile','Psychometric scale quality percentile')]):
        x0=74+j*61.3;X=x0+44.1
        p.panel(x0-14.7,5,'bc'[j],title)
        p.key(x0+3,12.3,'HRS',B);p.key(x0+24,12.3,'SHARE',I,'D')
        xx=p.xrange(x0,X,78,(38,67) if j else (-3,103),[40,45,50,55,60,65] if j else [0,25,50,75,100],xlab)
        yy=p.yrange(x0,18,78,(.425,.775),np.arange(.45,.76,.05),'Current response-behavior AUROC',lambda x:f'{x:.2f}',11.3)
        u=d[field];v=d.R_current_AUROC
        r=float(u.rank().corr(v.rank()))
        assert round(r,4)==one(rho,source_scope='all matched',x=field,y='R_current_AUROC').descriptive_spearman
        coef=np.polyfit(u,v,1)
        xl=np.array([u.min(),u.max()])
        p.path(xx(xl),yy(np.polyval(coef,xl)),L,.6,'--')
        for arm,color,m in [('HRS',B,'o'),('SHARE',I,'D')]:
            for a,b in zip(u[d.source==arm],v[d.source==arm]):
                p.mark(xx(a),yy(b),color,m,.84)
        stats[field]=dict(descriptive_spearman=r,ols_slope=float(coef[0]))
        p.t((x0+X)/2,94.8,f'n = 37 units, Spearman ρ = {norm(f"{r:.2f}")}',8,True,c=G)
    p.t(2.5,92.2,'Joint minus mean (95% CI)',7.6,True,'left',G)
    p.t(2.5,97.25,'II  +0.038 (0.034–0.042)',7.55,False,'left',I)
    p.t(31.9,97.25,'I  +0.077 (0.070–0.085)',7.55,False,'left',B)
    p.data=dict(original_database_joint_mean_difference_CI=pairing,unit_counts={'HRS':13,'SHARE':24},association=stats)
    return p
def fig2():
    p=Page(2,102)
    d=S/'21_合作博弈'
    a=csv(d/'budget_and_seed_sensitivity.csv')
    b=csv(d/'source_shapley.csv')
    i=csv(d/'source_interactions.csv')
    def select(f):return f[(f.unit=='equal_questionnaire_raw')&(f.game=='w')]
    a,b=map(select,(a,b))
    i=i[(i.unit=='equal_questionnaire_raw')&(i.game.isin(['w','BDR']))&(i.setting=='A')]
    assert len(a)==30 and len(b)==12 and len(i)==12 and i.seed.eq(13).all()
    p.panel(2,5,'a','Cohort contributions')
    p.panel(97,5,'b','Pairwise interactions')
    p.key(4,12.9,'Original size, seed 13',I)
    p.key(32.5,12.9,'Equal size, seed 13',B,'s')
    p.key(59.5,12.9,'Independent seed',N,'^',True)
    x=p.xrange(16,91,85,(-.005,.05),[0,.01,.02,.03,.04,.05],'Data Shapley value for response behaviors (ΔAUROC)')
    p.line(16,20,16,85)
    p.line(x(0),20,x(0),85,L,.6,'--')
    vals={}
    names=['HRS','SHARE','ELSA','MHAS']
    for k,cohort in enumerate(names):
        y=28.5+16*k
        p.t(14,y,cohort,7.9,False,'right')
        vals[cohort]={}
        for j,s in enumerate('ABC'):
            r=one(a,source_or_pair=cohort,setting=s,statistic='source phi')
            vr=one(b,source=cohort,setting=s)
            assert (r.estimate,r.lower95,r.upper95)==(vr.estimate,vr.lower95,vr.upper95)
            assert r.valid==1000 and r.seed==[13,13,20261208][j]
            assert r.budget==['native','equal K: 2200-2299','native'][j]
            p.whisk(x,y+(j-1)*4,r,[I,B,N][j],['o','s','^'][j],j==2)
            vals[cohort][s]=[float(z) for z in (r.estimate,r.lower95,r.upper95)]
    assert round(sum(v['A'][0] for v in vals.values()),3)==.047
    p.t(138.2,12.9,'Upper triangle, response gain  ·  Lower triangle, Model II',7.8,False,c=G)
    colors=cmap([WH,V,'#ACB8D9',I])
    left=114;top=25;w=15.95
    inter={}
    for j,name in enumerate(names):
        p.t(left+(j+.5)*w,21,name,7.9,True)
        p.t(left-2,top+(j+.5)*w,name,7.9,False,'right')
        for k,other in enumerate(names):
            if j==k:fc='#F1F3F6';txt='Self';cc=G
            else:
                game='w' if j<k else 'BDR'
                pair=':'.join(sorted((name,other),key=['HRS','ELSA','MHAS','SHARE'].index))
                r=one(i,setting='A',game=game,pair=pair)
                if j<k:assert one(a,setting='A',source_or_pair=pair,statistic='pair SII').estimate==r.estimate
                v=float(r.estimate)
                assert -.12<v<0
                inter[name+'/'+other]=v
                fc=colors(-v/.12);txt=norm(f'{v:.3f}');cc=WH if v<=-.095 else K
            p.rect(left+k*w,top+j*w,w,w,fc,WH,.85)
            p.t(left+(k+.5)*w,top+(j+.5)*w,txt,8.3,False,c=cc)
    assert len(inter)==12 and round(inter['SHARE/ELSA'],3)==-.017 and round(inter['ELSA/SHARE'],3)==-.085
    p.t(100,96.5,'Interaction',7.8,False,'left')
    p.t(120.2,96.5,'0',7.7)
    for j in range(120):p.rect(123+.355*j,95.25,.369,2.5,colors(j/119),border=False)
    p.t(167.7,96.5,'−0.120',7.7,False,'left')
    p.data=dict(valuation_with_CI=vals,ordered_interactions=inter,matrix_cell_mm=[w,w],
          sensitivity=['Original size, seed 13','Common training size of 2,200–2,299, seed 13','Original size, seed 20261208'],
          matrix_setting='A',matrix_seed=13,upper_triangle='Increment beyond demographics and history',lower_triangle='Model II AUROC')
    return p

def swarm(values,gen,edges):
    # Stable packing around true x coordinates. No participant is removed.
    i=np.clip(np.searchsorted(edges,values),0,len(edges)-1)
    order=gen.permutation(len(i))
    rank=order[np.argsort(i[order],kind='stable')]
    counts=np.bincount(i,minlength=len(edges))
    n=counts[i[rank]]
    pos=np.arange(len(rank))-np.repeat(counts.cumsum()-counts,counts)
    y=np.zeros(len(rank))
    y[rank]=((2*pos+1)/n-1)*.383*(n/counts.max())**.53
    return y
def fig3():
    p=Page(3,84)
    config=json.loads(source(F/'style.json').read_text('utf-8-sig'))
    assert config['gradient']==json.loads(source((D/'FiveCohort_Main_Fig3_4_5/style.json')).read_text('utf-8-sig'))['gradient']
    pal=cmap(config['gradient'])
    ref=csv(F/'Figure4_SHAP.csv')
    shown=[]
    for j,key in enumerate(['affect','somatic','person']):
        d=csv(F/f'points_{key}.csv')
        v=d[['phi_'+k for k in Q]].to_numpy(dtype=float)
        colors=d[['x_'+k for k in Q]].apply(pd.to_numeric).to_numpy(dtype=float)
        assert len(v)==ns[j] and len(d.filter(regex='^phi_').columns)==58 and np.isfinite(v).all()
        assert np.array_equal(np.argsort(-abs(v).mean(axis=0)),np.arange(7))
        expected=one(ref,title=panels[j],axis='overall')
        avg=np.array([expected['mean_abs_'+k] for k in Q])
        assert np.allclose(abs(v).mean(axis=0),avg,rtol=0,atol=1e-10)
        left=32.5+j*46.2;right=left+40.8
        p.panel(left-1.1,5,'abc'[j],['Affective subscale','Somatic-behavioral subscale','Person-level summary'][j])
        p.t((left+right)/2,10.9,['3 items   ·   n = 3,583','4 items   ·   n = 3,586','Calibrated   ·   n = 3,589'][j],7.8,c=G)
        x=p.xrange(left,right,71,(-.117,.158),[-.1,0,.1],None)
        p.line(left,14.3,left,71)
        p.line(x(0),14.3,x(0),71,L,.6,'--')
        xs=[];ys=[];cs=[]
        gen=np.random.default_rng(20261217)
        for i,key2 in enumerate(Q):
            y=18.5+8.08*i
            if not j:p.t(30.7,y,labels[i],7.8,False,'right')
            z=colors[:,i];ok=np.isfinite(z)
            cols=np.tile(mpl.colors.to_rgba(config['missing']),(len(v),1))
            if ok.any():
                lo,hi=np.quantile(z[ok],[.05,.95])
                if hi==lo:lo,hi=z[ok].min(),z[ok].max()
                cols[ok]=pal(np.clip((z[ok]-lo)/(hi-lo),0,1) if hi>lo else np.full(ok.sum(),.5))
            else:assert j==0 and key2=='logresvar'
            xs.extend(x(v[:,i]));ys.extend(y+8.08*swarm(v[:,i],gen,np.linspace(v.min(),v.max(),104)))
            cs.extend(cols)
        ix=gen.permutation(len(xs))
        assert len(xs)==len(v)*7 and min(xs)>left+.5 and max(xs)<right-.5 and min(ys)>14.4 and max(ys)<70.6
        p.obstacles.append(Bbox.from_extents(min(xs),min(ys),max(xs),max(ys)).padded(.22))
        p.ax.scatter(np.asarray(xs)[ix],np.asarray(ys)[ix],s=config['point_size'],alpha=config['point_alpha'],
                     c=np.asarray(cs)[ix],linewidths=0,rasterized=True,zorder=4)
        shown.append(dict(n=len(v),dots=len(ix),mean_absolute_shap=avg.tolist(),color_missing=int((~np.isfinite(colors)).sum())))
    for i in range(176):p.rect(171.1,19.5+i*.223,1.86,.231,pal(1-i/175),border=False)
    p.t(177.55,19.8,'High',7.55)
    p.t(177.55,58.6,'Low',7.55)
    p.t(177.55,39.2,'Indicator value',8.5,r=90)
    p.mark(175.3,65.4,config['missing'],'o',.94)
    p.t(175.3,69.6,'Missing',7.5)
    p.t(99,80,'SHAP value (change in predicted probability of frailty)',8.5)
    p.data=dict(distribution=shown,total_points=sum(s['dots'] for s in shown),common_order=labels,gradient=config['gradient'],
        export='600 dpi swarm layers with vector typography and axes. No participant keys exported.')
    return p

def fig4():
    p=Page(4,116)
    rows=csv(F/'Figure4_SHAP.csv')
    wb=pd.read_excel(source(F/'fig_04_data.xlsx'),sheet_name='T1_CHARLS',keep_default_na=False)
    assert len(rows)==len(wb)==30
    for field in ['title','axis','level']:
        assert rows[field].astype(str).equals(wb[field].astype(str))
    for field in ['n','auc']+['share_'+k for k in Q]+['mean_abs_'+k for k in Q]:
        assert np.allclose(pd.to_numeric(rows[field]),pd.to_numeric(wb[field]),atol=1e-10,rtol=0,equal_nan=True)
    calc=rows[['mean_abs_'+k for k in Q]].to_numpy(dtype=float)
    shares=rows[['share_'+k for k in Q]].to_numpy(dtype=float)
    assert np.max(np.abs(calc/calc.sum(axis=1,keepdims=True)-shares))<1e-9
    sub=csv(F/'T1_subgroups.csv')
    person=csv(QK/'T1_subgroups.csv')
    colors=[I,B,'#ABC5E2','#C2ACD8',N,'#7895B2','#E2DBED']
    auc_scale=cmap([V,'#A6C2DA',I])
    keys=[('age',l) for l in ['50-64','65-74','75-84','85+']]+[('sex',k) for k in ['1','2']]+[('education',k) for k in ['1','2','3']]
    groups=['50–64','65–74','75–84','≥85','Men','Women','Lower','Middle','Tertiary']
    yrow=[27+6.05*i+(i>3)*2.65+(i>5)*2.65 for i in range(9)]
    for j,(label,x0,y0) in enumerate(zip(labels+['Unavailable input'],[4,48.5,92,141]*2,[4.7]*4+[10.1]*4)):
        p.rect(x0,y0-1.18,4.35,2.36,colors[j] if j<7 else '#ABC5E2',WH,0,'////' if j==7 else None)
        p.t(x0+5.95,y0,label,7.65,False,'left')
    for y,lab in zip(yrow,groups):p.t(20.9,y,lab,7.65,False,'right')
    for lab,y in zip(['Age (years)','Sex','Education'],[np.mean(yrow[:4]),np.mean(yrow[4:6]),np.mean(yrow[6:])]):
        p.t(5,y,lab,7.7,True,r=90)
    absent=0;present=0
    for j,title in enumerate(['Affective subscale','Somatic subscale','Person-level summary']):
        x0=23.3+53.5*j;X=x0+37.2;left=X+2.3
        p.panel(x0,18.4,'abc'[j],title)
        p.t(left+5.25,18.4,'AUC',7.8,True)
        x=p.xrange(x0,X,84.4,(0,1),[0,.25,.5,.75,1],None,lambda a:f'{100*a:g}%')
        p.line(x0,23.9,x0,84.4)
        for k,(axis,level) in enumerate(keys):
            y=yrow[k]
            r=one(rows,title=panels[j],axis=axis,level=level)
            target=one(sub,layer=['affect','somatic','person_calibrated'][j],stratum=axis,level=level)
            if j==2:
                sr=one(person,stratum=axis if axis=='age' else axis+'_code',level=level if axis=='age' else level+'.0')
                assert sr.estimate==target.estimate
            end=0
            for m,indicator in enumerate(Q):
                width=float(r['share_'+indicator])
                a,b=x(end),x(end+width)
                hat='////' if (j==0 and m==2) else None
                p.rect(a,y-2.23,b-a,4.46,colors[m],WH,.09,hat)
                if width>=.10:p.t((a+b)/2,y,f'{100*width:.0f}',7.55,True,c=WH if m in [0,1] else K)
                end+=width
            assert abs(end-1)<1e-9
            if r.auc=='':
                assert (k in (3,8) and r.n<100 and target.status=='insufficient_support')
                p.rect(left,y-2.23,10.5,4.46,'#F3F5F9','#BEC9D8',0,'////')
                p.t(left+5.25,y,'—',7.9,True)
                absent+=1
            else:
                v=float(r.auc)
                assert (r.n>=100 and abs(v-float(target.estimate))<.000051)
                p.rect(left,y-2.23,10.5,4.46,auc_scale((v-.74)/.12))
                p.t(left+5.25,y,f'{v:.3f}',7.55,False,c=WH if v>.817 else K)
                present+=1
    assert present==21 and absent==6
    p.t(96.5,93.3,'Share of mean absolute SHAP across the seven indicators',8.5)
    p.t(3.2,101.3,'Verified literacy',8,True,'left')
    p.t(3.2,107,'Person-level AUC',7.65,False,'left',G)
    p.t(3.2,111.5,'(95% CI)',7.65,False,'left',G)
    lit=[]
    for j,name in enumerate(['Illiterate','Literate']):
        v=one(person,stratum='literacy_verified',level=f'{j}.0')
        a=[float(k) for k in (v.estimate,v.lower95,v.upper95)]
        lit.append(a)
        base=34.3+74.1*j
        p.t(base,101.3,name,7.85,True,'left')
        p.t(base+17.95,101.3,'n = '+v.people_band.replace('-','–'),7.6,False,'left',G)
        p.t(base,108.2,f'{a[0]:.3f} ({a[1]:.3f}–{a[2]:.3f})',7.7,False,'left')
        xp=scale(.65,.92,base+34,base+68)
        p.whisk(xp,106.2,pd.Series(dict(estimate=a[0],lower95=a[1],upper95=a[2])),I)
        p.line(xp(.65),108.8,xp(.92),108.8,L,.55)
        for tick in (.70,.80,.90):
            p.line(xp(tick),108.8,xp(tick),109.5,L,.55)
            p.t(xp(tick),111.9,f'{tick:.2f}',7.5,c=G)
    p.data=dict(participants=ns,shares_drawn=27,reported_auc=present,omitted_auc=absent,
        max_share_error=float(np.max(abs(shares.sum(axis=1)-1))),literacy_auc_95ci=lit,
        literacy='AUC only for verified subset. No literacy SHAP within either form or calibrated score.')
    return p

def fig5():
    p=Page(5,138)
    lab=S/'42_T1标准化决策'
    cols=['HRS','ELSA','SHARE','MHAS','CHARLS']
    groups=csv(S/'C9_bins.csv')
    groups=groups[(groups.primary_panel==True)&(groups.predicted!='')].copy()
    assert len(groups)==35 and set(groups.source)==set(cols)
    for field in ['predicted','observed']:groups[field]=pd.to_numeric(groups[field])
    clinic=csv(lab/'T1_CHARLS_calibration_bins.csv')
    both=csv(S/'12_个人校准与复评/T1_calibration_bins.csv')
    assert clinic.astype(str).equals(both[both.input=='BDR'][clinic.columns].astype(str).reset_index(drop=True))
    protected=both[both.bin<=2]
    assert len(protected)==4 and protected.observed.eq('').all() and protected.predicted.eq('').all()
    assert set(protected.people_band)<={'0','1-9','10-99'}
    both=both[both.predicted!=''].copy()
    for field in ['predicted','observed']:both[field]=pd.to_numeric(both[field])
    assert len(both)==16
    metrics=csv(lab/'T1_CHARLS_calibration_metrics.csv')
    vals={key:[float(z) for z in one(metrics,measure=key)[['estimate','lower95','upper95']]] for key in ['binary_Brier','calibration_slope']}
    assert vals==dict(binary_Brier=[.143,.138,.149],calibration_slope=[1.204,1.101,1.314])
    comp=csv(S/'12_个人校准与复评/T1_person.csv')
    assert one(comp,input='BDR',layer='person_calibrated',measure='binary_Brier').estimate==vals['binary_Brier'][0]
    ref=one(comp,input='BD',layer='person_calibrated',measure='binary_Brier')
    assert ref.estimate==.157
    vals['reference_Brier']=[float(z) for z in (ref.estimate,ref.lower95,ref.upper95)]
    tol=csv(lab/'T1_CHARLS_development_miss_tolerance.csv')
    cap=csv(lab/'T1_CHARLS_fixed_capacity.csv')
    ci=csv(QK/'T1_clinical.csv')
    ci=ci[ci.kind=='detected_per_1000']
    p.panel(2,4.5,'a','Calibration across cohorts')
    p.panel(94,4.5,'b','Person-level calibration in China')
    p.panel(2,73,'c','Development targets and reassessment in China')
    p.panel(94,73,'d','Detection at fixed capacity in China')
    ticks=[0,.2,.4,.6,.8,1]
    for j,x0 in enumerate([15,107]):
        X=x0+70.3
        x=p.xrange(x0,X,55,(0,1),ticks,'Predicted probability of frailty')
        y=p.yrange(x0,15,55,(0,1),ticks,'Observed frailty proportion')
        p.line(x(0),y(0),x(1),y(1),L,.6,'--')
        if j==0:
            for name,col,m,px,open_ in zip(cols,[N,'#8599B8',B,'#9674B5',I],['s','v','D','^','o'],[5.1,18.9,34.9,53.5,71.8],[True,False,False,True,False]):
                p.key(px,10.6,name if name!='CHARLS' else 'External CHARLS',col,m,open_)
                z=groups[groups.source==name].sort_values('bin')
                assert np.all(np.diff(z.bin)==1)
                p.path(x(z.predicted),y(z.observed),col,.78)
                for x1,y1 in zip(z.predicted,z.observed):
                    p.mark(x(x1),y(y1),col,m,.76,open_)
        else:
            for k,txt,col,xl in [('BDR','Model II',I,111.5),('BD','Disease-history reference',B,136.3)]:
                z=both[both.input==k].sort_values('bin')
                assert z.bin.tolist()==list(range(3,11))
                p.key(xl,10.6,txt,col,'o',k=='BD','--' if k=='BD' else '-')
                p.path(x(z.predicted),y(z.observed),col,.94,'--' if k=='BD' else '-')
                for x1,y1 in zip(z.predicted,z.observed):p.mark(x(x1),y(y1),col,'o',.82,k=='BD')
            p.t(109.1,17.6,'Model II',7.65,True,'left',I)
            p.t(109.1,21.6,'Brier = 0.143, slope = 1.204',7.65,False,'left',I)
            p.t(109.1,26.4,'Disease-history reference',7.65,True,'left',B)
            p.t(109.1,30.4,'Brier = 0.157',7.65,False,'left',B)
    x=p.xrange(15,85.3,125,(4,26),[5,10,15,20,25],'Missed-case target in development (%)')
    y=p.yrange(15,85,125,(-2.5,100),[0,20,40,60,80,100],'Observed rate in China (%)')
    assert np.allclose(tol.miss,1-tol.sensitivity)
    assert tol.development_miss_tolerance_percent.tolist()==[5,10,15,20,25]
    assert one(tol,development_miss_tolerance_percent=10).miss==.04
    for k,txt,col,m,px,ls in [('miss','Missed cases',I,'o',13.4,'-'),('fpr','False positives',B,'s',39.1,'--'),('referred_fraction','Referrals',N,'^',68.1,'-')]:
        p.key(px,79.45,txt,col,m,False,ls)
        gaps=x(tol.development_miss_tolerance_percent)
        event=y(tol[k]*100)
        p.path(gaps,event,col,.98,ls)
        for x1,y1 in zip(gaps,event):p.mark(x1,y1,col,m,.9)
    p.t(19,109.5,'10% development target',7.65,True,'left',I)
    p.t(19,113.8,'4.0% missed in China',7.65,False,'left',I)
    p.line(x(10),116.2,x(10),y(4)-1.2,I,.6,'--')
    x=p.xrange(107,177.3,125,(0,4),[],None)
    y=p.yrange(107,85,125,(140,560),[150,250,350,450,550],'Cases detected per 1,000')
    p.t(142.15,133.7,'Reassessment places per 1,000',8.5)
    p.key(111.5,79.45,'Model II',I)
    p.key(136.3,79.45,'Disease-history reference',B,'s',True)
    gain=one(ci,arm='BDR-BD',level=500)
    assert [gain.estimate,gain.lower95,gain.upper95]==[14.8,5.3,23.6]
    gains=[];detected=[]
    for idx,capacity in enumerate([200,300,500]):
        xx=[118.5,140.1,163.4][idx]
        p.line(xx,125,xx,126)
        p.t(xx,128.45,str(capacity),7.8)
        pair=[]
        for j,(k,m,col) in enumerate([('BD','s',B),('BDR','o',I)]):
            row=one(ci,level=capacity,arm=k)
            assert one(cap,places_per_1000=capacity,input=k).detected_per_1000==row.estimate
            pair.append(row.estimate)
            xm=xx-2.25+4.5*j
            p.line(xm,y(row.lower95),xm,y(row.upper95),col,.85)
            for yy in [row.lower95,row.upper95]:p.line(xm-.98,y(yy),xm+.98,y(yy),col,.8)
            p.mark(xm,y(row.estimate),col,m,.93,not j)
        detected.append([float(pair[1]),float(pair[0])])
        diff=round(float(pair[1]-pair[0]),1)
        gains.append(diff)
        assert diff==[2.5,5.2,14.8][idx]
        if idx==2:
            assert detected[-1]==[461.7,446.9]
            p.t(xx,86.3,'461.7 vs 446.9  (+14.8)',7.85,True,c=I)
            p.t(xx,90.1,'95% CI 5.3–23.6',7.55,c=G)
        else:p.t(xx,y(pair[1])-4.9,f'+{diff:.1f}',8.15,True,c=I)
    p.data=dict(calibration_points_by_cohort=groups.source.value_counts().to_dict(),calibration_points_by_model=both.input.value_counts().to_dict(),
        calibration_intervals=vals,shown_bins=list(range(3,11)),detected_model_vs_reference=detected,capacities=[200,300,500],paired_or_descriptive_gains=gains,
        capacity_500_paired_interval=[float(gain.lower95),float(gain.upper95)],
        missed_rates=tol.miss.tolist(),false_positive_rates=tol.fpr.tolist(),referral_rates=tol.referred_fraction.tolist())
    return p

def main():
    assert __debug__
    reports=[f().save() for f in (fig1,fig2,fig3,fig4,fig5)]
    joint=SU/'FINAL_5_Supplementary_Figures_PrintProof.pdf'
    images=[]
    with fitz.open() as doc:
        for j in range(1,6):
            with fitz.open(SU/f'Supplementary_Fig_{j}.pdf') as page:
                doc.insert_pdf(page)
                pagepix=page[0].get_pixmap(dpi=110)
                images.append(hashlib.sha256(pagepix.samples).hexdigest())
        raw=doc.tobytes(garbage=4,deflate=True,no_new_id=True)
    with fitz.open(stream=raw,filetype='pdf') as check:
        assert len(check)==5
        for j,pg in enumerate(check):
            assert hashlib.sha256(pg.get_pixmap(dpi=110).samples).hexdigest()==images[j]
    joint.write_bytes(raw)
    assert all(digest(D/k)==sha for k,sha in uses.items())
    captions=SD/'sfig_captions.json'
    assert len(json.loads(captions.read_bytes()))==5
    checks=[c for q in reports for c in q['checks']]
    assert len(checks)==25
    qc=dict(status='PASS',scope='Supplementary figure rendering, source consistency and physical layout',
        geometry_source_note='Data availability changes relative to the requested specifications are documented under source_limits.',
        overlap_count=sum(c['overlap_count'] for c in checks),zebra_patches=0,outside_count=sum(c['outside_count'] for c in checks),
        text_pairs=sum(c['text_pairs'] for c in checks),text_path_tests=sum(c['text_path_tests'] for c in checks),
        text_marker_tests=sum(c['text_marker_tests'] for c in checks),render_count=len(checks),
        dpi=600,preview_dpi=300,fonts=fonts,inputs_sha256=uses,script_sha256=digest(Path(__file__)),
        captions_sha256=digest(captions),proof_sha256=digest(joint),proof_pages=len(images),rendered_page_match=True,
        figures=reports,source_limits=[
           '1a uses the new models in the four-original-database comparison including the original SHARE sites, not the restricted 18-country pooled AUROC.',
           '2a shows three sensitivity analyses, with 95% confidence intervals. 2b uses the original sample sizes, seed 13, for the response increment and the full model.',
           '3 uses the released purple-to-gold SHAP scale for comparability with the main figure, with rasterized point layers and vector labels.',
           '4 shows verified literacy AUCs only in the calibrated person-level subset. Literacy-stratified SHAP was unavailable.',
           '5b shows the calibrated Model II and calibrated disease-history reference models in 0.10-wide probability intervals 3–10. The first two intervals were withheld under disclosure rules.',
           '5d uses observed detection estimates, with intervals from the companion clinical table. Only the 500-place contrast has its own paired confidence interval.'])
    assert qc['overlap_count']==qc['outside_count']==0
    (SD/'sfig_qc.json').write_bytes((json.dumps(qc,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8'))
    print('Five supplementary figures and print proof complete',flush=True)
if __name__=='__main__':main()
