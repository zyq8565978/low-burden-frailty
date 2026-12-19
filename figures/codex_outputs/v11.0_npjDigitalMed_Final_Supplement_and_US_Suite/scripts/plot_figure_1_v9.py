"""Regenerate Figure 1 on the approved workstation, without network access.

python -I -B -X utf8 scripts/plot_figure_1_v9.py

Use this edition's workbench, data/ and codex_outputs/ trees. Existing
deliveries are preserved. Further runs write to a fresh child of v9.0.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_v9 import *
import sources_v9, measurements_v9, architecture_v9, validation_v9
import openpyxl,PIL,datetime,platform

def draw(data):
    chart=Canvas()
    measurements_v9.draw(chart,data)
    architecture_v9.draw(chart,data)
    validation_v9.draw(chart,data)
    return chart

def source_postflight(c,d):
    need(d['model_columns']==c.records['specifications']['columns'] and d['feature_groups']==c.records['specifications']['feature_groups'],'Matrix mapping')
    need(d['overall_n']==9810 and d['panel']=='Overseas pooled','SHAP population')
    need(len(d['inputs_sha256'])==26,'Input coverage')
    need([float(a) for a in d['shown_shares_pct']]==c.records['shares']['printed_pct'],'Printed proportions')
    need(len(d['budgets'])==5 and d['budget_selection']['development_nominated_pct']==40,'Budget selection')
    need(d['domains']==dict(five_cohort_subgroups=43,five_cohort_bins=35,quotas_per_1000=[200,300,500],miss_targets_pct=[5,10,15,20,25]),'Outcomes')
    need(all(digest(WB/key)==h for key,h in d['inputs_sha256'].items()),'Source hashes at close')
    scale=c.records['shares']['width_per_pct_mm']
    err=max(abs(c.roles['shap_share_'+str(i)].get_width()/scale-v) for i,(_,v) in enumerate(d['shares']))
    need(err<1e-12,'Bar accuracy')
    return dict(share_total_pct=d['share_total'],shown_total_pct=math.fsum(map(float,d['shown_shares_pct'])),
                n=d['overall_n'],share_error_max=err,external_AUROC_data_error_max=c.records['curves']['max_data_error'],
                numerical_tolerance=1e-12,source_integrity=True)

def main():
    if not __debug__: raise RuntimeError('Use Python without -O')
    before=snapshot()
    spec=WB/'Codex_工程书_v9.0_顶刊单色石板海军蓝统一风格Figure1重构版.md'
    need(digest(spec)==ORDER_SHA,'Design brief identity')
    print('Prior files',before['files'],'in',before['directories'],'directories',flush=True)
    sources=sources_v9.load()
    c=draw(sources)
    visual=bundle_check(c)
    checks=[];formats={};files={}
    for fmt,dpi,suffix in [(None,72,None),('png',300,'_preview.png'),('png',600,'.png'),('pdf',72,'.pdf'),('svg',72,'.svg')]:
        result,buf=render(c,dpi,fmt)
        print(result['backend'],dpi,'labels',result['text_count'],'edges',result['path_count'],
              'contacts',result['text_edge_contacts'],'overlap',result['overlap_pairs'],'outside',result['outside'],flush=True)
        checks.append(result)
        if suffix:
            key='main_figures/Figure_1'+suffix
            files[key]=buf
            if fmt=='png':formats[suffix]=postpng(c,buf,dpi)
            if fmt=='pdf':formats[suffix]=postpdf(c,buf)
            if fmt=='svg':formats[suffix]=postsvg(c,buf)
    plt.close(c.fig)
    accuracy=source_postflight(c,sources)
    zeros={a:sum(t[a] for t in checks) for a in ['text_edge_contacts','overlap_pairs','outside','card_spills']}
    need(not any(zeros.values()) and len(files)==4 and len(checks)==5 and len(formats)==4,'Verification results')
    need(snapshot()==before,'Historical snapshot before publication')
    target=OUT
    qname='QC_report_v9.0.json'
    if (target/'main_figures').exists() or (target/qname).exists():
        target=OUT/('repeat_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        target.mkdir(exist_ok=False)
    (target/'main_figures').mkdir(exist_ok=False)
    hashes={}
    for name,b in files.items():
        p=target/name
        need(p.resolve().is_relative_to(OUT.resolve()),'Destination')
        with p.open('xb') as f:f.write(b)
        hashes[name]=sha(b)
        need(digest(p)==hashes[name],'Persisted figure')
    scripts={p.name:digest(p) for p in sorted(SD.iterdir()) if p.is_file()}
    end=snapshot()
    need(end==before and end['changed_count']==0,'Historical snapshot after publication')
    qc=dict(edition='v9.0',status='PASS',offline=True,figure='Figure_1',dimensions_mm=[W,H],
      work_order_sha256=ORDER_SHA,previous_editions=end,changed_count=end['changed_count'],**zeros,
      dpi=600,preview_dpi=300,files_sha256=hashes,scripts_sha256=scripts,inputs_sha256=sources.pop('inputs_sha256'),
      font='Times New Roman',formula_font='STIX',windows_font_sha256=FONTS,pdf_fonttype=42,
      svg_text='Ordinary text stays editable. The original math runs use glyph outlines for systems without STIX.',
      jargon_hit_count=visual['banned_jargon_hits'],header_fill=HEAD,nav_fill=NAV,unapproved_colour_count=visual['unapproved_colours'],
      layout=visual,render_checks=checks,format_checks=formats,source_assertions=accuracy,source_data=sources,
      drawing=c.records,connector_geometry=c.arrows,
      interpretation=[
        'Overall is the 9,810-person pooled overseas test population. The denominator is the seven current indicators. China is excluded from that panel.',
        'Reported source-level counts and pooled counts use separate disclosure bands. The approximate total is a design label, not an exact participant count.',
        'The illustrative profile grid contains no individual records. The frailty index uses observed deficits and requires 27 to 30 items.',
        'The 40% training-label budget was chosen in development. The 60% saving is nominal relative to the full training budget. The prespecified comparison used 60% of training labels. No causal explanation or equivalence claim is inferred.',
        'The score comparison shows the calibrated international and uncalibrated local AUROCs descriptively. The three care pathways are illustrative.',
        'Equation bounds include glyphs and fraction rules. Every text object was compared to all drawn path boundaries after adding stroke width and a clearance. Typography was measured independently using the three requested raster resolutions and the PDF and SVG backends. PDF spans and render traces were checked again after export.'],
      software=dict(python=platform.python_version(),matplotlib=mpl.__version__,numpy=np.__version__,openpyxl=openpyxl.__version__,
        pymupdf=fitz.VersionBind,pillow=PIL.__version__),
      reproduce='python -I -B -X utf8 scripts/plot_figure_1_v9.py')
    with (target/qname).open('xb') as f:
        f.write((json.dumps(qc,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8'))
    need(json.loads((target/qname).read_bytes())==qc and snapshot()==end,'Readback and final protection')
    print('PASS',target,accuracy,flush=True)
if __name__=='__main__':main()
