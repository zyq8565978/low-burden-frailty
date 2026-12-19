"""Offline build from approved local inputs. Run with python -I -B -X utf8 plot_gallery_v91.py.
The seven unmodified v9.0 modules are local dependencies. Run only this entry point.
On a repeat, freshly render all themes and verify the saved edition without overwriting it.
"""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plot_figure_1_v9 import *
import audit_v9 as audit
from inks_v91 import ORDER_SHA91,ORDER,themes,paint
from sheet_v91 import sheet,SHEET

SNAP='db9292cf38927640e910d4a1c55d90dbe5899b6b9567c30a3d61ce02a4113dbd'
REFSHA='decd4dfa7e0d841a3eee77e333b64f4ad3a1d597a570fd2b46f8e067640eba29'
OLD=OUT.parent/'v9.0_Editorial_SlateNavy_Figure1'
PREFIX='main_figures/Figure_1'
REPORT=OUT/'QC_report_v9.1.json'
COLUMNS=['overlap_pairs','text_edge_contacts','card_spills','outside']
def history():
    f=SD/'history_before.json'
    need(digest(f)==SNAP,'Original inventory identity')
    before=json.loads(f.read_bytes())
    dirs=sorted(p for p in OUT.parent.iterdir() if p.is_dir() and p!=OUT)
    need(len(dirs)==12 and {d.name for d in dirs}=={k.split('/')[0] for k in before},'Historical directories')
    after={p.relative_to(OUT.parent).as_posix():[digest(p),p.stat().st_mtime_ns] for d in dirs
           for p in sorted(d.rglob('*')) if p.is_file()}
    changes=sorted(k for k in set(after)|set(before) if before.get(k)!=after.get(k))
    need(not changes and len(before)==496,'Historical changes '+str(changes[:8]))
    key=lambda x:sha(canonical({k:v[0] for k,v in x.items()}))
    return dict(directories=len(dirs),files=len(before),inventory='scripts/history_before.json',manifest_sha256=SNAP,
        directory_counts={d.name:sum(p.startswith(d.name+'/') for p in after) for d in dirs},
        history_policy='All file names, SHA-256 digests and nanosecond modification timestamps checked.',
        before_digest=key(before),after_digest=key(after),changed_count=len(changes),changed_files=changes)

def hashes(buf,fmt):
    if fmt=='svg':
        # The entire serialized SVG, including IDs, paths and text, except for RGB paints.
        clean=re.sub(rb'((?:stroke|fill):\s*)#[0-9a-fA-F]{6}\b',rb'\g<1>#000000',buf)
        return dict(svg_except_ink=sha(clean))
    with fitz.open(stream=buf,filetype='pdf') as pdf:
        pg=pdf[0]
        glyphs=[[t[k] for k in ('font','size','dir','chars')] for t in pg.get_texttrace()]
        paths=[[p[k] for k in ('type','items','rect','width','dashes','lineJoin','lineCap','closePath')] for p in pg.get_drawings()]
        return dict(pdf_glyphs_and_positions=sha(canonical(glyphs)),pdf_path_geometry=sha(str(paths).encode()))

def reference():
    path=OLD/'QC_report_v9.0.json'
    need(digest(path)==REFSHA,'Reference report')
    r=json.loads(path.read_bytes())
    need(r['status']=='PASS' and not any(r[k] for k in COLUMNS),'Prior validation')
    need(r['windows_font_sha256']==FONTS,'Times New Roman identity')
    scripts={k:h for k,h in r['scripts_sha256'].items() if k.endswith('.py')}
    need(len(scripts)==7 and all(digest(SD/k)==h==digest(OLD/'scripts'/k) for k,h in scripts.items()),'Unmodified modules')
    need(all(digest(OLD/k)==h for k,h in r['files_sha256'].items()),'Reference figures')
    signatures={}
    for fmt in ('svg','pdf'):signatures.update(hashes((OLD/(PREFIX+'.'+fmt)).read_bytes(),fmt))
    return r,dict(version='v9.0',report_sha256=REFSHA,original_scripts=scripts,files_sha256=r['files_sha256'],
        signature=signatures,original_path=OLD.name)

def png_check(c,raw,dpi,p):
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        dd=np.asarray(im.info['dpi'])
        need(max(abs(dd-dpi))<.1 and max(abs(np.asarray(im.size)*25.4/dd-[W,H]))<.09,'PNG dimensions')
        need(im.getchannel('A').getextrema()==(255,255),'Opacity')
        pic=im.convert('RGB')
        bb=ImageChops.difference(pic,Image.new('RGB',im.size,'white')).getbbox()
        need(bb and min(*bb[:2],im.width-bb[2],im.height-bb[3])>0,'Clipped edge')
        samples=[]
        def match(x,y,colour):
            pix=pic.getpixel((int(x*dpi/25.4),int(y*dpi/25.4)))
            need(pix==tuple(bytes.fromhex(colour[1:])),('Raster fill',x,y,colour,pix))
            samples.append(colour)
        for x,y,x1,y1 in c.cards.values():match(x+.53,y+3.35,p['header_fill'])
        for y,y1,_ in BANDS:match(4.1,y+5,p['rail_fill'])
        match(96.5,70.72,p['crown'])
        match(0,0,WHITE)
        for i in range(7):
            a=c.roles['shap_share_'+str(i)].get_bbox()
            match((a.x0+a.x1)/2,(a.y0+a.y1)/2,p['structure'])
        for idx in range(2):
            a=c.roles['count_line_'+str(idx)].get_bbox()
            match((a.x0+a.x1)/2,(a.y0+a.y1)/2,p['highlight' if idx else 'structure'])
        for tag,obj in c.roles.items():
            if tag.startswith('prompt_'):
                a=obj.get_bbox()
                match((a.x0+a.x1)/2,(a.y0+a.y1)/2,rgb(obj.get_facecolor()))
        return dict(pixels=list(im.size),dpi=dpi,encoded_dpi=dd.tolist(),visible_bbox_px=list(bb),
            cropped_edges=0,colour_samples=len(samples),background=WHITE)

def build_theme(theme,data,r,lock):
    name=theme[0]
    c=draw(data)
    inputs=bundle_check(c)
    need(canonical(inputs)==canonical(r['layout']) and canonical(c.arrows)==canonical(r['connector_geometry']),'Card and connector geometry')
    need(canonical(c.records)==canonical(r['drawing']),'Values and equations')
    inks=paint(c,*theme)
    expect=set(inks['paints'])
    results=[];formats={};files={};sig={}
    oldset=audit.ALLOWED
    try:
        audit.ALLOWED=expect
        for fmt,dpi,suffix in [(None,72,None),('png',300,'_preview.png'),('png',600,'.png'),('pdf',72,'.pdf'),('svg',72,'.svg')]:
            result,buf=render(c,dpi,fmt)
            need(result['evaluated_text_path_pairs']==59430 and not any(result[k] for k in COLUMNS),'Collision gates')
            results.append(result)
            if suffix:
                files[name+'/Figure_1'+suffix]=buf
                if fmt=='png':
                    test=png_check(c,buf,dpi,inks)
                    need(all(test[k]==r['format_checks'][suffix][k] for k in ('pixels','visible_bbox_px','encoded_dpi')),'Raster footprint')
                else:
                    test=(audit.postsvg if fmt=='svg' else audit.postpdf)(c,buf)
                    sig.update(hashes(buf,fmt))
                formats[suffix]=test
        need(sig==lock['signature'],'Vector or type mismatch '+name+' '+repr(sig))
        need(results==r['render_checks'],'Backend test agreement')
        numerical=source_postflight(c,data)
        need(numerical==r['source_assertions'],'Numeric discrepancies')
    finally:
        audit.ALLOWED=oldset
        plt.close(c.fig)
    zeros={k:sum(t[k] for t in results) for k in COLUMNS}
    need(not any(zeros.values()) and len(files)==4 and len(formats)==4 and len(results)==5,'Theme checks')
    print(name,'PASS',zeros,'SVG and PDF match v9.0 geometry',flush=True)
    return files,dict(status='PASS',**zeros,ink_checks=inks,render_checks=results,format_checks=formats,
        source_assertions=numerical,signature=sig,geometry_identical=True,values_identical=True)

def keep(p,raw):
    need(p.resolve().is_relative_to(OUT.resolve()),'Output containment')
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        with p.open('xb') as f:f.write(raw)
    need(digest(p)==sha(raw),'On-disk digest mismatch '+p.name)
    return sha(raw)

def main():
    need(__debug__ and OUT.name=='v9.1_Figure1_Harmonized_Theme_Gallery','Run only in the v9.1 directory without -O')
    before=history()
    r,lock=reference()
    print('History validated',before['directories'],before['files'],flush=True)
    data=sources_v9.load()
    d={k:v for k,v in data.items() if k!='inputs_sha256'}
    need(data['inputs_sha256']==r['inputs_sha256'] and canonical(d)==canonical(r['source_data']),'Data re-computation')
    need(mpl.rcParams['mathtext.fontset']=='stix' and mpl.rcParams['pdf.fonttype']==42 and mpl.rcParams['svg.fonttype']=='none','Font settings')
    reports={};all_files={};previews=[];legends=[]
    for theme in themes():
        name=theme[0]
        files,q=build_theme(theme,data,r,lock)
        reports[name]=q
        all_files.update(files)
        previews.append(files[name+'/Figure_1_preview.png'])
        legends.append([theme[1]['RAIL_FILL'],theme[2],theme[3]])
    need(len(reports)==5 and len(all_files)==20 and len({sha(v) for v in all_files.values()})==20,'File inventory')
    previews.append((OLD/(PREFIX+'_preview.png')).read_bytes())
    legends.append([NAV,NAVY,RUST])
    all_files[SHEET],sheet_check=sheet(previews,legends)
    print('Six native-resolution previews verified',flush=True)
    zeros={k:sum(t[k] for t in reports.values()) for k in COLUMNS}
    need(not any(zeros.values()) and history()==before,'Publication gates')
    written={k:keep(OUT/k,b) for k,b in all_files.items()}
    for n in reports:
        need({p.relative_to(OUT).as_posix() for p in (OUT/n).iterdir()}=={k for k in written if k.startswith(n+'/')},'Theme deliverables')
    scripts={p.name:digest(p) for p in sorted(SD.iterdir()) if p.is_file()}
    end=history()
    need(end==before and end['changed_count']==0 and digest(ORDER)==ORDER_SHA91,'History and brief')
    need(all(digest(WB/key)==val for key,val in data['inputs_sha256'].items()),'Source hashes after output')
    checks=[test for t in reports.values() for test in t['render_checks']]
    need(len(checks)==25 and sum(c['backend']=='Agg' for c in checks)==15,'Backend coverage')
    qc=dict(edition='v9.1',status='PASS',offline=True,figure='Figure_1',dimensions_mm=[W,H],
      work_order_sha256=ORDER_SHA91,previous_editions=end,changed_count=end['changed_count'],**zeros,
      reference=lock,theme_count=len(reports),theme_files=20,geometry_matches=5,theme_details=reports,
      contact_sheet=sheet_check,dpi=600,preview_dpi=300,raster_checks=15,vector_checks=10,
      evaluated_text_path_pairs_per_render=59430,total_text_path_pairs=sum(t['evaluated_text_path_pairs'] for t in checks),
      total_text_pairs=sum(t['text_pairs'] for t in checks),files_sha256=written,scripts_sha256=scripts,
      inputs_sha256=data['inputs_sha256'],source_data=d,source_assertions=r['source_assertions'],sources_match_v9=True,
      drawings_match_v9=True,drawing_sha256=sha(canonical(r['drawing'])),font='Times New Roman',formula_font='STIX',
      windows_font_sha256=FONTS,pdf_fonttype=42,svg_text=r['svg_text'],unapproved_colour_count=0,
      geometry_check='Only fill and stroke RGB codes were masked for the SVG byte comparison. PDF glyphs, coordinates, sizes and vector geometry were compared independently.',
      colour_policy='Theme 2 uses the explicit allocation in the brief. Steel blue for structure and random control, indigo for highlights and the three-step indigo matrix. Neutral secondary lines use the rail edge colour in each edition.',
      software=dict(python=platform.python_version(),matplotlib=mpl.__version__,numpy=np.__version__,openpyxl=openpyxl.__version__,
        pymupdf=fitz.VersionBind,pillow=PIL.__version__),
      reproduce='python -I -B -X utf8 scripts/plot_gallery_v91.py')
    keep(REPORT,(json.dumps(qc,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8'))
    need(canonical(json.loads(REPORT.read_bytes()))==canonical(qc) and history()==end,'Final readback')
    print('PASS',len(written),'images incl. contact sheet',end['changed_count'],'historical changes',flush=True)
if __name__=='__main__':main()
