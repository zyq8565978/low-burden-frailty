"""Figure 2d. Re-register the six unaltered 600 dpi swarm layers on editable axes."""
if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v5 import *
import base64
import re
import xml.etree.ElementTree as ET

_TITLES = {
    'Overseas pooled': 'Overall',
    'HRS': 'HRS · US',
    'ELSA': 'ELSA · England',
    'SHARE': 'SHARE · Europe',
    'MHAS': 'MHAS · Mexico',
    'CHARLS': 'External CHARLS · China',
}
_LABELS = {
    'asinmiss': 'Item non-response', 'mdistance': 'Aberrant response',
    'logresvar': 'Response inconsistency', 'extreme': 'Extreme response',
    'gnorm': 'Guttman errors', 'u3': 'Person-fit (U3)', 'lz': 'Person-fit (lz)',
}


def _ranking():
    f = io.BytesIO(raw('fig_03_data.xlsx'))
    df = pd.read_excel(f, sheet_name=['five_cohorts', 'five_cohorts_7'])
    full, seven = df['five_cohorts'], df['five_cohorts_7']
    keys = ['panel', 'feature']
    for data, n in [(full, 58), (seven, 7)]:
        check(set(data.panel) == set(_TITLES) and not data.duplicated(keys).any()
              and data.groupby('panel').size().eq(n).all() and data.n.notna().all()
              and data.groupby('panel').n.nunique().eq(1).all(),
              f'Main swarm: {n} unique features in each of six panels with consistent sample sizes')
    detail = seven.merge(full.loc[full.feature.isin(_LABELS)], on=keys,
                         how='outer', validate='1:1', indicator=True, suffixes=('', '_58'))
    check(len(detail) == 42 and detail['_merge'].eq('both').all()
          and all(detail[k].equals(detail[k + '_58']) for k in ['n', 'mean_abs', 'mean_signed', 'share_58']),
          'Main swarm: exact agreement on all 42 response-indicator rows across both worksheets')
    counts = {p: int(full.loc[full.panel == p, 'n'].unique().item()) for p in _TITLES}
    total = sum(counts.values()) - counts['Overseas pooled']
    check(list(counts.values()) == [9810, 1066, 973, 6501, 1270, 3586] and total == 13396
          and total - counts['CHARLS'] == counts['Overseas pooled'],
          'Main swarm: five cohort sizes, four overseas cohorts pooled once', counts=counts, total=total)
    ranks = {}
    for panel in counts:
        g = seven.loc[seven.panel == panel].sort_values('mean_abs', ascending=False)
        check(g['rank'].tolist() == list(range(1, 8)) and set(g.feature) == set(_LABELS)
              and np.allclose(g.share_7, g.mean_abs / g.mean_abs.sum(), atol=1e-10, rtol=0),
              f'Main swarm: mean absolute SHAP ranks and normalized shares for {panel}')
        ranks[panel] = [_LABELS[k] for k in g.feature]
    return counts, ranks, total


def _segment(el):
    d = el.find('./{*}path').attrib['d']
    return np.array([float(c) for c in d.replace('M', '').replace('L', '').split()])


def _source_axes(group, panel, title, features, expected_zero):
    children = group.findall('./{*}g')
    ticks = [item for c in children for item in c.findall('./{*}g')]
    def select(prefix):
        return [t for t in ticks if t.get('id', '').startswith(prefix)]
    ys, xs = select('ytick_'), select('xtick_')
    rows = [t.find('.//{*}text').text for t in ys]
    source_title = children[-1].find('./{*}text').text
    check(rows == features and source_title == title.replace('CHARLS · China', 'CHARLS'),
          f'Main swarm: original SVG panel, sample size and all seven feature labels match for {panel}')
    grids = np.array([_segment(t.find('./{*}g')) for t in ys])
    baseline = _segment([c for c in children if c.get('id', '').startswith('patch_')][-1])
    zero = _segment([c for c in children if c.get('id', '').startswith('line2d_')][0])
    x0, bottom, x1, bottom2 = baseline
    tick_labels = [t.find('.//{*}text').text for t in xs]
    tick_vals = [float(v.replace('−', '-')) for v in tick_labels]
    tick_pos = np.array([float(t.find('.//{*}use').attrib['x']) for t in xs])
    z = zero[0]
    px05 = tick_pos[tick_vals.index(.05)]
    check(x0 < z < x1 and bottom == bottom2 == zero[1] and zero[2] == z == expected_zero
          and z == tick_pos[tick_vals.index(0)] and px05 > z and np.all(grids[:, 0] == x0)
          and np.all(grids[:, 2] == x1) and np.all(grids[:, 1] == grids[:, 3]),
          f'Main swarm: baseline, zero, 0.05 tick and horizontal guides parsed for {panel}')
    limits = (np.array([x0, x1]) - z) * .05 / (px05 - z)
    return limits, tick_vals, tick_labels, tick_pos, z, grids[:, 1]


def _overlay(fig, group, W, H, panel, offset_pt=(0.,0.)):
    ims = group.findall('.//{*}image')
    check(len(ims) == 1, f'Main swarm: one embedded image in {panel}')
    img = ims[0]
    x, y, w, h = [float(img.get(k)) for k in ('x', 'y', 'width', 'height')]
    tf = re.fullmatch(r'scale\(1 -1\) translate\(0 -([\d.]+)\)', img.get('transform'))
    data = img.get('{http://www.w3.org/1999/xlink}href')
    check(tf is not None and float(tf[1]) == h and data.startswith('data:image/png;base64,'),
          f'Main swarm: source-local PNG and vertically reflected SVG transform for {panel}')
    blob = base64.b64decode(''.join(data.partition(',')[2].split()), validate=True)
    with Image.open(io.BytesIO(blob)) as source:
        check(source.format == 'PNG' and source.mode == 'RGBA'
              and np.allclose(np.array(source.size) * 72 / 600, [w, h], atol=1e-8, rtol=0),
              f'Main swarm: native lossless RGBA at 600 dpi for {panel}')
        arr = np.array(source)
    arr_up = np.flipud(arr)
    band = arr_up.shape[0] // 7
    first = int(arr_up[:band, :, 3].sum())
    last = int(arr_up[-band:, :, 3].sum())
    check(first > 3 * last > 0, f'Main swarm: flipud alpha orientation for {panel}', first=first, last=last)
    # The only geometric operation applied to each original layer is translation.
    x0, top0 = x, -y
    x += offset_pt[0]
    y -= offset_pt[1]
    target_w, target_h = np.array(fig.get_size_inches()) * 72
    rect = [x / target_w, (target_h - (-y + h)) / target_h, w / target_w, h / target_h]
    layer = fig.add_axes(rect, frameon=False, zorder=3, label='swarm_' + panel)
    layer.set_axis_off()
    im = layer.imshow(arr_up, origin='upper', interpolation='none', aspect='auto', resample=False)
    pos = layer.get_position()
    dims = np.array(fig.get_size_inches()) * 72
    discrepancy = np.max(np.abs(np.array([pos.x0, 1-pos.y1, pos.width, pos.height])
                                * np.tile(dims, 2) - [x, -y, w, h]))
    check(discrepancy < 1e-6 and np.array_equal(im.get_array(), arr_up),
          f'Main swarm: pixel-identical upright image and original layer extent for {panel}')
    return dict(flipud='PASS', first_row_alpha=first, last_row_alpha=last, alpha_ratio=first/last,
                original_image_box_pt=[x0,top0,w,h],offset_pt=list(offset_pt),
                image_box_pt=[x, -y, w, h], layer_error_pt=float(discrepancy),
                pixels=[arr.shape[1], arr.shape[0]], native_dpi=600,
                source_png_sha256=hashlib.sha256(blob).hexdigest())


def draw(fig, centres):
    counts, ranks, total = _ranking()
    svg = ET.fromstring(raw('fig_03_five_cohorts.svg'))
    l, t, W, H = map(float, svg.attrib['viewBox'].split())
    check((l, t, W, H) == (0, 0, 518.740157, 263.622047), 'Main swarm: original SVG viewBox')
    groups = {c.get('id'): c for c in svg.findall('.//{*}g') if c.get('id', '').startswith('axes_')}
    zeros = [105.980357, 268.939622, 427.310039, 110.395065, 265.735132, 427.726008]
    check(fig.ww==183. and fig.hh==182., "Figure 2 size for swarms")
    info = []
    headers = []
    for i, (panel, label) in enumerate(_TITLES.items()):
        r, c = divmod(i, 3)
        group = groups[f'axes_{i + 1}']
        # Match the original captions before applying the new display names.
        original = {'Overseas pooled': 'Pooled test sets', 'SHARE': 'SHARE · Europe / Israel'}.get(panel, label)
        source_title = f'{original}  (n = {counts[panel]:,})'
        title = (f'{label} (4 cohorts, n = {counts[panel]:,})' if panel == 'Overseas pooled'
                 else f'{label} (n = {counts[panel]:,})')
        limits, ticks, tick_labels, tick_pos, z, guides = _source_axes(
            group, panel, source_title, ranks[panel], zeros[i])
        # All dimensions in points reference the upper-left of each original axis.
        # Set each new axis x-centre to the actual matrix centre. The y gap
        # between rows is reduced, but each swarm retains its original size.
        old_x_pt = W * (.146 + c * .311)
        old_top_pt = H * (1 - (.584 - r * .466) - .345)
        new_x_pt = centres[c] * 72 / 25.4 - W * .154 / 2
        new_top_pt = (98.86,140.55)[r] * 72 / 25.4
        dx,dy = new_x_pt-old_x_pt, new_top_pt-old_top_pt
        ax = box(fig,new_x_pt*25.4/72,new_top_pt*25.4/72,W*.154*25.4/72,H*.345*25.4/72)
        ax.set_gid('d_swarm_'+str(i+1))
        rect = list(ax.get_position().bounds)
        ax.set_xticks(ticks, tick_labels, fontsize=5.85)
        ax.set_yticks(np.arange(7), ranks[panel], fontsize=6.05)
        ax.set(xlim=limits, ylim=(6.64, -.64))
        ax.tick_params(axis='y', pad=2.5, length=0)
        ax.tick_params(axis='x', pad=2, length=2, width=.5)
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', ls=(0, (1, 2.4)), lw=.43, color='#D2D4D9')
        ax.axvline(0, color='#73767C', lw=.55, zorder=1)
        headers.append(toptext(fig,centres[c],(95.45,137.03)[r],title,6.1,True,ha='center'))
        layer = _overlay(fig, group, W, H, panel,(dx,dy))
        # Transform back to PDF points from the actual data transform, independently of DPI.
        pt = 72 / fig.dpi
        zerr = abs(ax.transData.transform((0., 0.))[0] * pt - (z+dx))
        tk = ax.transData.transform(np.column_stack((ticks, np.zeros(len(ticks)))))[:, 0] * pt
        row_y = (fig.bbox.height - ax.transData.transform(np.column_stack(
            (np.zeros(7), np.arange(7))))[:, 1]) * pt
        tick_err = np.max(np.abs(tk - (tick_pos+dx)))
        guide_err = np.max(np.abs(row_y - (guides+dy)))
        recovered = ax.transData.inverted().transform(np.column_stack(
            ((tick_pos+dx) / pt, np.zeros(len(ticks)))))[:, 0]
        xerr = np.max(np.abs(recovered - ticks))
        check(zerr < 1e-4 and tick_err < 1e-4 and guide_err < 1e-4 and xerr < 1e-6,
              f'Main swarm: zero, tick and feature-row registration for {panel}')
        info.append(dict(panel=panel, title=title, n=counts[panel], features=ranks[panel],
                         axis_rect=rect, source_zero_pt=z, merged_zero_pt=z+dx, zero_error_pt=float(zerr),
                         tick_error_pt=float(tick_err), grid_error_pt=float(guide_err),
                         xlim=limits.tolist(), x_roundtrip_error=float(xerr), **layer))

    # A vector colour scale keeps the six native swarms as the only raster objects.
    cmap = mpl.colors.LinearSegmentedColormap.from_list('response',
            ['#46107D', '#872094', '#C3327C', '#F66B58', '#FFB665'])
    bar = box(fig,177.85,105.3,1.20,55.65)
    bar.set_axis_off()
    edges = np.linspace(0, 1, 257)
    bar.pcolormesh([0, 1], edges, ((edges[:-1] + edges[1:])/2)[:, None],
                   vmin=0, vmax=1, cmap=cmap, shading='flat', edgecolors='face',
                   linewidth=.1, rasterized=False)
    bar.set(xlim=(0, 1), ylim=(0, 1))
    toptext(fig,178.45,102.37,'High',6.25,ha='center')
    toptext(fig,178.45,163.55,'Low',6.25,ha='center')
    toptext(fig,180.95,133.13,'Indicator value',6.40,ha='center',rotation=90)
    fig.add_artist(mpl.lines.Line2D([178.45/fig.ww], [1-167.34/fig.hh], transform=fig.transFigure,
                   marker='o', ms=4.65, mec='none', mfc='#ADB3BA', ls='none'))
    toptext(fig,178.45,170.23,'Missing',5.98,ha='center')
    toptext(fig,91.5,179.14,'SHAP value (change in predicted probability of frailty)',7.1,ha='center')
    fig.canvas.draw()
    gap_mm = (bar.bbox.x0 - max(t.get_window_extent(fig.canvas.get_renderer()).x1
                               for t in headers)) * 25.4 / fig.dpi
    check(gap_mm >= 1., 'Main swarm: title-to-colour-scale clearance of at least 1 mm: '+str(gap_mm))
    check(headers[0].get_text()=='Overall (4 cohorts, n = 9,810)' and
          headers[3].get_text()=='SHARE · Europe (n = 6,501)' and
          all(not re.search('Israel|Pooled test sets|Not reported|Available estimates', t.get_text())
              for t in fig.findobj(Text)), 'Main swarm: clean captions after original source checks')
    return dict(title_to_scale_gap_mm=float(gap_mm), panels=info, flipud='PASS', flipud_layers=len(info),
                     zero_line_max_error_pt=max(p['zero_error_pt'] for p in info),
                     total_n=total, sample_sizes=counts, ranked_features_checked=42)
