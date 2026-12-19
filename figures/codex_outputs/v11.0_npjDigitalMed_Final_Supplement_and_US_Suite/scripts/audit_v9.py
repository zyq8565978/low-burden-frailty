"""Reject outside text, path contacts, text overlaps and invalid colours on every backend."""
from canvas_v9 import *
import warnings
HISTORY='ee472532005fa3d2fe50c633b24eade9e00d3a424ebb3cafe9ad1c0f122393e3'
ORDER_SHA='194f746f794ebf3c0e94f657eec1de3b25a760e81c820a43cb3fe92d24f619ef'
BANNED=re.compile(r'(?<![A-Za-z0-9_])(?:BDR|AUX_BDR|BD|BR|T1|A4|C9|G18|G19|CITL|UNVERIFIED)(?![A-Za-z0-9_])|\.(?:csv|xlsx|json|py)\b|mdistance|gnorm|asinmiss|logresvar|equal_questionnaire_raw',re.I)

def snapshot():
    src=SD/'history_before.json'
    need(digest(src)==HISTORY,'Historical inventory hash')
    before=json.loads(src.read_bytes())
    dirs=sorted(x.name for x in OUT.parent.iterdir() if x.is_dir() and x!=OUT)
    need(len(dirs)==11 and set(dirs)=={k.split('/')[0] for k in before},'History names')
    after={p.relative_to(OUT.parent).as_posix():[digest(p),p.stat().st_mtime_ns]
           for d in dirs for p in sorted((OUT.parent/d).rglob('*')) if p.is_file()}
    changes=sorted(k for k in set(after)|set(before) if before.get(k)!=after.get(k))
    need(not changes,'Changed historical files '+repr(changes[:8]))
    key=lambda x:sha(canonical({k:v[0] for k,v in x.items()}))
    return dict(directories=len(dirs),files=len(before),inventory='scripts/history_before.json',manifest_sha256=HISTORY,
        directory_counts={d:sum(p.startswith(d+'/') for p in after) for d in dirs},
        history_policy='All relative names, SHA-256 digests and nanosecond modification timestamps compared.',
        before_digest=key(before),after_digest=key(after),changed_count=len(changes),changed_files=changes)

def bundle_check(c):
    need(np.allclose(c.fig.get_size_inches()*25.4,[W,H],rtol=0,atol=1e-10),'Chart size')
    need(len(c.fig.artists)==len(c.paths) and len(c.labels)==len(c.fig.texts) and not c.fig.axes,'Full artist inventory')
    for tag,path,sw,solid in c.paths:
        art=c.roles[tag]
        if isinstance(art,Line2D):
            need(rgb(art.get_color()) in ALLOWED,tag+' ink')
        else:
            for ink in (art.get_edgecolor(),art.get_facecolor()):
                if ink[3]:need(rgb(ink) in ALLOWED,tag+' shape colour')
    for obj in c.labels:
        need(rgb(obj.get_color()) in ALLOWED and obj.get_fontproperties().get_name()=='Times New Roman','Text colour and font')
        need(not BANNED.findall(obj.get_text()),'Jargon '+obj.get_text())
        need(obj.get_text() not in ('a','b','c','(a)','(b)','(c)'),'Panel letter')
    def group(prefix):
        return [a for name,a in c.roles.items() if name.startswith(prefix)]
    def same(prefix,n,colour):
        v=group(prefix)
        need(len(v)==n and {rgb(a.get_facecolor()) for a in v}=={colour},prefix)
    for tag,n,colour in [('band_',3,BAND),('navigation_',3,NAV),('paper_',8,WHITE),('header_',8,HEAD),('crown_',1,NAVY),('shap_share_',7,NAVY)]:
        same(tag,n,colour)
    need(all(q.get_height()==6.2 for q in group('header_')),'Header heights')
    need(c.roles['crown_2_2'].get_height()==1.35 and c.roles['crown_2_2'].get_width()==60,'One crown')
    need(all(a.get_linewidth()==.55 for a in group('outline_')+group('navigation_')+group('band_')),'Outer borders')
    nav=[o for o in c.labels if o.get_gid().startswith('stage_')]
    need(len(nav)==3 and all(o.get_fontsize()==8.6 and o.get_weight()=='bold' and o.get_rotation()==90 for o in nav),'Navigation typography')
    need(len(group('outline_'))==8 and len(c.cards)==8 and len(group('score_box_'))==4 and len(group('development_branch_'))==2,'Structure')
    need(len(group('arrowhead_'))==sum(1+int(p['both']) for p in c.arrows),'Arrow count')
    need(all(np.ptp(a.get_xy(),axis=0).max()<=.950001 for a in group('arrowhead_')),'Compact arrows')
    need(all(all(np.min(abs(s))<1e-12 for s in np.diff(np.array(p['points']),axis=0)) and p['width_pt']==.6 for p in c.arrows),'Orthogonal arrows')
    need(sum(isinstance(a,Polygon) for a in c.roles.values())==len(group('arrowhead_'))+1,'No large triangle arrows')
    need(len(group('method_lock_'))==3 and len(group('prompt_'))==29 and len(group('member_'))==5,'TabPFN structure')
    need(all(c.roles[f'profile_{i}_{j}'].get_width()==c.roles[f'profile_{i}_{j}'].get_height()==2.1 for i in range(4) for j in range(10)),'40 coded responses')
    need(all(c.roles[f'count_line_{q}'].get_height()==1 for q in (0,1)),'Census strips')
    return dict(single_panel=True,bands=3,cards=8,nav_fill=NAV,title_fill=HEAD,card_fill=WHITE,header_height_mm=6.2,
        crown_card='2.2',crown_height_mm=1.35,crown_count=1,crown_fill=NAVY,connector_linewidth_pt=.6,
        arrowheads=len(group('arrowhead_')),arrowhead_length_mm=.95,orthogonal_connectors=len(c.arrows),
        artist_paths=len(c.paths),text_objects=len(c.labels),math_runs=sum('$' in a.get_text() for a in c.labels),
        min_text_size_pt=min(a.get_fontsize() for a in c.labels),allowlist=sorted(ALLOWED),
        banned_jargon_hits=0,unapproved_colours=0,large_arrows=0,coordinates_mm=c.cards)

def inspect(c,boxes,kind,dpi):
    # The logical frame of each equation includes its own accents, indices and
    # fraction rules. All other strokes, rectangle sides and fills are tested.
    canvas=Bbox.from_bounds(0,0,W,H)
    items=list(boxes.values())
    overlaps=[];off=[];touch=[];spill=[]
    gap=.025
    for (s,b,owner),(z,r,_) in itertools.combinations(items,2):
        if b.overlaps(r):overlaps.append([s,z])
    for s,b,key in items:
        if not (canvas.contains(*b.min) and canvas.contains(*b.max)):off.append(s)
        if key in c.cards:
            x,y,x1,y1=c.cards[key]
            inner=Bbox.from_extents(x,y+6.2,x1,y1)
            if not (inner.contains(*b.min) and inner.contains(*b.max)):spill.append([key,s])
    for ident,path,sw,solid in c.paths:
        bounds=path.get_extents()
        pen=sw*PT/2
        bb=bounds.padded(pen)
        if not (canvas.contains(*bb.min) and canvas.contains(*bb.max)):off.append(ident)
        candidates=bb.padded(gap)
        for s,b,k in items:
            if candidates.overlaps(b) and path.intersects_bbox(b.padded(pen+gap),filled=solid):
                touch.append([ident,s])
    need(len(boxes)==len(c.labels),'Not every text object was measured')
    return dict(backend=kind,dpi=dpi,text_count=len(items),path_count=len(c.paths),
         evaluated_text_path_pairs=len(c.paths)*len(items),text_pairs=len(items)*(len(items)-1)//2,
         safety_padding_mm=gap,overlap_pairs=len(overlaps),text_edge_contacts=len(touch),outside=len(off),card_spills=len(spill),
         issues={'overlaps':overlaps,'contacts':touch,'off_canvas':off,'spills':spill})

def render(c,dpi,fmt=None,check=True):
    fig=c.fig
    fig.set_dpi(dpi)
    boxes={}
    draw=Text.draw
    def measure(obj,renderer):
        # Render equations as original STIX vector outlines in the SVG only.
        # Their private-use glyphs cannot depend on a reader's installed fonts.
        if fmt=='svg' and '$' in obj.get_text():
            with mpl.rc_context({'svg.fonttype':'path'}):result=draw(obj,renderer)
        else:
            result=draw(obj,renderer)
        if obj.get_visible() and obj.get_text().strip():
            bb=obj.get_window_extent(renderer)
            sx=W/fig.bbox.width;sy=H/fig.bbox.height
            bounds=Bbox.from_extents(bb.x0*sx,H-bb.y1*sy,bb.x1*sx,H-bb.y0*sy)
            boxes[id(obj)]=(obj.get_text(),bounds,c.owners[id(obj)])
        return result
    Text.draw=measure
    buf=io.BytesIO()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message='.*[Gg]lyph.*missing.*')
            if fmt is None:fig.canvas.draw()
            else:fig.savefig(buf,format=fmt,dpi=dpi if fmt=='png' else 600,facecolor=WHITE,transparent=False)
    finally:Text.draw=draw
    result=inspect(c,boxes,'Agg' if fmt in [None,'png'] else fmt,dpi)
    if check:need(not any(result['issues'].values()),str(result))
    return result,buf.getvalue()

def postpdf(c,raw):
    with fitz.open(stream=raw,filetype='pdf') as pdf:
        need(len(pdf)==1,'PDF pages')
        pg=pdf[0]
        size=np.array([pg.rect.width,pg.rect.height])*PT
        need(max(abs(size-[W,H]))<1e-4,'PDF media')
        need(not pg.get_images(),'Vector objects')
        fonts=pg.get_fonts()
        names=[f[3].split('+')[-1] for f in fonts]
        need(all(n.startswith(('TimesNewRoman','STIX')) for n in names) and
            any(n.startswith('STIX') for n in names) and any(n.startswith('TimesNewRoman') for n in names),'PDF fonts')
        need(all(f[1]=='ttf' and f[2]=='Type0' and len(pdf.extract_font(f[0])[3])>0 for f in fonts),'Embedded Type0 TrueType')
        art=pg.get_drawings()
        colours={rgb(k[a]) for k in art for a in ['color','fill'] if k[a]}
        runs=pg.get_texttrace()
        colours|={rgb(t['color']) for t in runs}
        need(colours==ALLOWED,'PDF paint set '+str(colours^ALLOWED))
        spans=[s for b in pg.get_text('dict',flags=0)['blocks'] for l in b.get('lines',[]) for s in l['spans']]
        need(all(s['font'].startswith(('TimesNewRoman','STIX')) for s in spans),'PDF spans')
        text=pg.get_text()
        need(not BANNED.search(text) and '\ufffd' not in text,'PDF text content')
        required=['Illustrative response profiles','Five cohorts','9,810','32 ensemble members','40%',
             '30-item frailty index','0.797 vs 0.802','0.748, +0.035','+0.047 AUROC','+0.078 AUROC','0.817 vs 0.809',
             'Δ = +0.008','35 probability bins','43 age','0.11','0.14','0.23','0.31','22.2k / 5.8k','T = 0.8','seed 13']
        need(all(v in text for v in required),'Missing PDF values '+str([v for v in required if v not in text]))
        edges=[(tag,path,sw,solid,path.get_extents().padded(sw*PT/2)) for tag,path,sw,solid in c.paths]
        labels=[];boxes=[];edges_hit=[];outside=[]
        for name,group in [('span',spans),('trace',runs)]:
            for s in group:
                label=s['text'] if name=='span' else ''.join(chr(ch[0]) for ch in s['chars'])
                if not label.strip():continue
                bb=Bbox.from_extents(*(np.asarray(s['bbox'])*PT))
                if not pg.rect.contains(fitz.Rect(s['bbox'])):outside.append(label)
                for tag,path,sw,solid,ext in edges:
                    if ext.overlaps(bb) and path.intersects_bbox(bb.padded(sw*PT/2),filled=solid):
                        edges_hit.append([name,tag,label])
                if name=='trace' and s['font'].startswith('TimesNewRoman') and len(label.strip())>1:
                    labels.append((label,bb))
        clashes=[(s,t) for (s,a),(t,b) in itertools.combinations(labels,2) if a.overlaps(b)]
        need(not edges_hit and not outside and not clashes,('PDF checks',edges_hit[:12],outside[:8],clashes[:6]))
        return dict(embedded_fonts=names,dimensions_mm=size.tolist(),vector_only=True,shapes=len(art),text_spans=len(spans),
            text_runs=len(runs),outside=len(outside),text_edge_contacts=len(edges_hit),prose_overlaps=len(clashes),colours=sorted(colours))
def postsvg(c,raw):
    root=ET.fromstring(raw)
    need(not root.findall('.//{*}image'),'No bitmaps in SVG')
    sz=np.array([float(root.get(k).removesuffix('pt'))*PT for k in ['width','height']])
    need(max(abs(sz-[W,H]))<1e-5,'SVG media')
    xml=raw.decode()
    colours={cc.upper() for cc in re.findall(r'(?:stroke|fill):\s*(#[a-fA-F0-9]{6})',xml)}
    need(colours==ALLOWED,'SVG colour set '+str(colours^ALLOWED))
    text=root.findall('.//{*}text')
    need(len(text)==sum('$' not in a.get_text() for a in c.labels),'SVG prose count')
    need(all('Times New Roman' in x.get('style','') for x in text),'SVG labels')
    need(not BANNED.search(' '.join(''.join(t.itertext()) for t in text)),'SVG text')
    refs={k.get('id') for k in root.iter() if k.get('id')}
    need(len(refs)==sum(1 for k in root.iter() if k.get('id')),'Unique SVG IDs')
    families=set()
    for ref in root.findall('.//{*}use'):
        ident=ref.get('{http://www.w3.org/1999/xlink}href')[1:]
        need(ident in refs and ident.startswith(('TimesNewRoman','STIX')),'Vector glyph '+ident)
        families.add(ident.rsplit('-',1)[0])
    need(any(s.startswith('STIX') for s in families),'STIX formula paths')
    for t in c.labels:
        g=root.find(".//{*}g[@id='"+t.get_gid()+"']")
        need(g is not None and (g.find('.//{*}use') is not None if '$' in t.get_text() else g.find('.//{*}text') is not None),'SVG text groups')
    # Review output geometry independent of the construction calls.
    def get(tag):
        v=root.find(".//{*}g[@id='"+tag+"']/{*}path")
        need(v is not None,'Path '+tag)
        return np.asarray([float(k) for k in re.findall(r'-?\d+(?:\.\d+)?',v.get('d'))]).reshape(-1,2)*PT,v.get('style','').upper()
    maxerr=0.
    for k in ['budget_guided','budget_random']+['shap_share_'+str(i) for i in range(7)]+['header_'+key for key in c.cards]+['crown_2_2']:
        coords,style=get(k)
        obj=c.roles[k]
        if isinstance(obj,Rectangle):
            a,b,w,h=obj.get_bbox().bounds
            expect=np.array([[a,b],[a+w,b],[a+w,b+h],[a,b+h]])
            need(rgb(obj.get_facecolor()) in style,'Rectangle fill '+k)
        else:
            expect=obj.get_xydata()
            need(rgb(obj.get_color()) in style,'Curve ink '+k)
        maxerr=max(maxerr,float(np.max(np.abs(coords-expect))))
    need(maxerr<1e-6,'SVG rounding bound')
    return dict(vector_only=True,dimensions_mm=sz.tolist(),live_times_labels=len(text),math_runs_as_vector_paths=len(c.labels)-len(text),
        vector_glyph_sources=sorted(families),unresolved_references=0,ink_set=sorted(colours),path_max_rounding_mm=maxerr)
def postpng(c,raw,dpi):
    with Image.open(io.BytesIO(raw)) as im:
        im.load();dd=np.asarray(im.info['dpi'])
        need(max(abs(dd-dpi))<.1 and max(abs(np.asarray(im.size)*25.4/dd-[W,H]))<.09,'PNG geometry')
        need(im.getchannel('A').getextrema()==(255,255),'Opaque canvas')
        pic=im.convert('RGB')
        bb=ImageChops.difference(pic,Image.new('RGB',im.size,'white')).getbbox()
        need(bb and min(*bb[:2],im.width-bb[2],im.height-bb[3])>0,'Cut border')
        def match(x,y,colour):
            pix=pic.getpixel((int(x*dpi/25.4),int(y*dpi/25.4)))
            need(pix==tuple(bytes.fromhex(colour[1:])),('Raster fill',x,y,colour,pix))
        for k,(x,y,x1,y1) in c.cards.items():match(x+.53,y+3.35,HEAD)
        for y,y1,_ in BANDS:match(4.1,y+5,NAV)
        match(96.5,70.72,NAVY)
        match(0,0,WHITE)
        for i in range(7):
            a=c.roles['shap_share_'+str(i)].get_bbox()
            match((a.x0+a.x1)/2,(a.y0+a.y1)/2,NAVY)
        return dict(pixels=list(im.size),dpi=dpi,encoded_dpi=dd.tolist(),visible_bbox_px=list(bb),
                    cropped_edges=0,colour_samples=20,background=WHITE)
