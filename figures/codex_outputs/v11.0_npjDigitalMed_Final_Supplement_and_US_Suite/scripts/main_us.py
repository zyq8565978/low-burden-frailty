"""Produce the US edition from the selected figures and the verified local data."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plot_gallery_v91 import *
T=OUT/'main_figures'
T.mkdir(exist_ok=True)
LOCK=OUT.parent/'v10.0_FINAL_Locked_Five_Main_Figures'
manifest=json.loads((LOCK/'FINAL_5_MAIN_FIGURES_MANIFEST.json').read_text('utf-8-sig'))
data=sources_v9.load()
chart=draw(data)
bundle_check(chart)
theme=next(themes())
theme[1]['HEADER_FILL']='#EEF2F6'
inks=paint(chart,*theme)
audit.ALLOWED=set(inks['paints'])
corrections={'SHARE (15 countries)':'SHARE (Europe)','behaviours':'behaviors','prioritisation':'prioritization'}
for x,y in corrections.items():
    item,=[i for i in chart.labels if x in i.get_text()]
    item.set_text(item.get_text().replace(x,y))
checks=[];files={};formats={}
for fmt,dpi,suffix in [(None,72,None),('png',300,'_preview.png'),('png',600,'.png'),('pdf',72,'.pdf'),('svg',72,'.svg')]:
    r,b=render(chart,dpi,fmt)
    checks.append(r)
    if suffix:
        if fmt=='png':test=png_check(chart,b,dpi,inks)
        elif fmt=='pdf':test=audit.postpdf(chart,b)
        elif fmt=='svg':
            test=audit.postsvg(chart,b)
            old=(LOCK/'Figure_1.svg').read_bytes()
            expected=old.replace(b'behaviours',b'behaviors').replace(b'prioritisation',b'prioritization').replace(b'#e4ecf5',b'#eef2f6')
            need(old.count(b'#e4ecf5')==8 and expected==b,'Unspecified edits to Figure 1')
        formats[suffix]=test
        files['Figure_1'+suffix]=b
plt.close(chart.fig)
assertions=source_postflight(chart,data)
for i in range(2,6):
    name=f'Figure_{i}'
    for suffix in formats:
        b=(LOCK/(name+suffix)).read_bytes()
        need(sha(b)==manifest[name][suffix]['sha256'],'Locked source')
        files[name+suffix]=b
with fitz.open() as combined:
    for i in range(1,6):
        with fitz.open(stream=files[f'Figure_{i}.pdf'],filetype='pdf') as src:
            need(len(src)==1 and abs(src[0].rect.width*25.4/72-183)<.001,'Page width')
            combined.insert_pdf(src)
    files['FINAL_5_Main_Figures_US_PrintProof.pdf']=combined.tobytes(garbage=4,deflate=True,no_new_id=True)
for name,b in files.items():(T/name).write_bytes(b)
q=dict(ink_checks=inks,render_checks=checks,format_checks=formats,source_assertions=assertions,locked_copies=16,
       first_svg_verified_edits=['behaviors','prioritization','8 header backgrounds #EEF2F6'],files={k:sha(v) for k,v in files.items()})
(SD/'main_qc.json').write_text(json.dumps(q,indent=1),'utf8')
print('Main',len(files),assertions,[x['overlap_pairs'] for x in checks])
