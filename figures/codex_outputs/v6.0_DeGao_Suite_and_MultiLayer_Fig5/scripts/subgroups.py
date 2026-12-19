"""Five-cohort contribution bars and AUC tiles, top of Figure 4."""
from common_v6 import *
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from decimal import Decimal, ROUND_HALF_UP

KEYS = ('asinmiss', 'mdistance', 'logresvar', 'extreme', 'gnorm', 'u3', 'lz')
NAMES = ('Item non-response', 'Aberrant response', 'Response inconsistency',
         'Extreme response', 'Guttman errors', 'Person-fit (U3)', 'Person-fit (lz)')
TITLES = {
    'HRS': 'HRS · US', 'ELSA': 'ELSA · England', 'SHARE': 'SHARE · Europe',
    'MHAS': 'MHAS · Mexico', 'CHARLS': 'External CHARLS · China',
}
ROWS = [('age', x) for x in ('50-64', '65-74', '75-84', '85+')] + [
    ('sex', '1'), ('sex', '2'), ('education', '1'), ('education', '2'), ('education', '3')]
LEVELS = ('50–64 y', '65–74 y', '75–84 y', '≥85 y', 'Male', 'Female', 'Low', 'Middle', 'High')
Y = [0, 1, 2, 3, 4.36, 5.36, 6.72, 7.72, 8.72]
WITHHELD = dict(facecolor='#ECEEF2', edgecolor='#CFD5DF', hatch='/////', linewidth=0)
UNOBSERVED = dict(edgecolor='#ffffffba', hatch='////', linewidth=0)


def _data():
    table = pd.read_excel(io.BytesIO(raw('fig_04_data.xlsx')), sheet_name='five_cohorts',
                          engine='openpyxl', dtype={'level': str})
    style = json.loads(raw('style.json').decode('utf-8-sig'))
    check([style['segments'][k].upper() for k in KEYS] ==
          ['#C1AE99', '#F36F5A', '#63CADF', '#35B59E', '#637BA1', '#FBAD8E', '#A3ADCE']
          and [s.upper() for s in style['auc_gradient']] ==
          ['#FFF8F5', '#F4C4BB', '#E78073', '#D85650'] and fm.FontProperties().get_name() == 'Times New Roman',
          'Figure 4: style.json locks all seven segment colours, AUC scale and typeface')
    check(len(table) == 50 and set(table.title) == set(TITLES)
          and not table.duplicated(['title', 'axis', 'level']).any()
          and all(set(zip(g.axis, g.level)) == set(ROWS + [('overall','all')])
                  for _, g in table.groupby('title')),
          'Figure 4: five cohorts with one overall and nine stratum rows each')
    counts = table.loc[table.axis == 'overall'].set_index('title').n.loc[list(TITLES)]
    check(counts.tolist() == [1066, 973, 6501, 1270, 3586] and counts.sum() == 13396,
          'Figure 4: overall sample sizes agree in panel order')
    groups = table.loc[table.axis != 'overall'].set_index(['title', 'axis', 'level'])
    available = groups.loc[groups.status == 'estimated']
    hidden = groups.loc[groups.status != 'estimated']
    check(len(groups) == 45 and len(available) == 44 and
          list(hidden.index) == [('MHAS', 'education', '2')] and
          hidden.status.item() == 'complementary_suppression' and hidden.auc.item() == .70 and
          hidden[['share_'+k for k in KEYS]].isna().all().all(),
          'Figure 4: MHAS middle education shares suppressed, AUC retained independently')
    check(groups.auc.notna().sum() == 43 and groups.auc.dropna().between(.5, .9).all() and
          set(groups[groups.auc.isna()].index) == {('MHAS', 'age', '85+'), ('CHARLS', 'age', '85+')},
          'Figure 4: all 43 released AUCs, only two missing at age 85 years or above')
    flags = available[['available_'+k for k in KEYS]]
    check(flags.isin([0, 1]).all().all() and (flags == 0).sum().sum() == 9 and
          flags.available_extreme.eq(0).equals(pd.Series(
              flags.index.get_level_values('title') == 'ELSA', index=flags.index)),
          'Figure 4: all nine unobserved segments are ELSA extreme responses')
    values = available[['mean_abs_'+k for k in KEYS]].to_numpy(float)
    shares = available[['share_'+k for k in KEYS]].to_numpy(float)
    check(np.isfinite(values).all() and (values >= 0).all() and
          np.allclose(shares, values/values.sum(axis=1, keepdims=True), atol=3e-12, rtol=0) and
          np.allclose(shares.sum(axis=1), 1, atol=5e-12, rtol=0),
          'Figure 4: each of 44 released bars matches seven normalized mean absolute SHAP values')
    return groups, style, counts


def _key(fig, style, cmap, right):
    # Single reserved cell, third column in row 1. The gradient is fully vector.
    labels = (*NAMES, 'No observed indicator', 'Withheld stratum')
    entries = []
    for j, text in enumerate(labels):
        y = 8.1 + 3.91*j
        x = right + 5.3
        if j < len(KEYS):
            opts = dict(facecolor=style['segments'][KEYS[j]], edgecolor='none', linewidth=0)
        elif j == len(KEYS):
            opts = dict(facecolor=style['segments']['extreme'], **UNOBSERVED)
        else:
            opts = WITHHELD
        patch = Rectangle((x/183, (fig.hh-y-1.05)/fig.hh), 4.4/183, 2.1/fig.hh,
                          transform=fig.transFigure, clip_on=False, **opts)
        fig.add_artist(patch)
        entries.append((patch,toptext(fig, x+6.0, y, text, 6.3)))
    check([p.get_hatch() for p,t in entries] == [None]*7 + ['////','/////']
          and all(t.get_fontsize()==6.3 for p,t in entries),
          'Figure 4: seven solid legend entries and two distinct 6.3 pt hatch entries')
    scale = fig.add_axes([(right+5.3)/fig.ww, 1-44.85/fig.hh, 37/fig.ww, 1.9/fig.hh])
    boundaries = np.linspace(.5, .9, 257)
    scale.pcolormesh(boundaries, [0, 1], ((boundaries[:-1]+boundaries[1:])/2)[None, :],
                     shading='flat', cmap=cmap, norm=Normalize(.5,.9), edgecolors='face', lw=.08)
    scale.set(xlim=(.5,.9), ylim=(0,1))
    scale.set_yticks([])
    ticks = np.linspace(.5, .9, 5)
    scale.set_xticks(ticks, [f'{t:.1f}' for t in ticks], fontsize=6)
    scale.tick_params(axis='x', pad=1.4, length=2)
    toptext(fig, right+3.55, 43.90, 'AUC', 6.4, True, ha='right')
    return entries


def draw(fig,columns,frame_width):
    groups, style, counts = _data()
    bar_width_mm = frame_width / 1.156
    cmap = LinearSegmentedColormap.from_list('released_auc', style['auc_gradient'])
    colors = style['segments']
    # The aligned frame encompasses both the contribution axis and the AUC column.
    bars, tiles, ratios, hatches, suppressed, panels = [], {}, [], [], [], []
    prop = FontProperties(family='Times New Roman', size=5.2)
    renderer = fig.canvas.get_renderer()
    for i, (name, title) in enumerate(TITLES.items()):
        row, col = divmod(i if i < 2 else i+1, 3)
        ax = fig.add_axes([columns[col]/fig.ww,1-(7.30+row*48.30+35.48)/fig.hh,bar_width_mm/fig.ww,35.48/fig.hh])
        ax.set_gid("a_"+name)
        ax.set(xlim=(0, 100), ylim=(9.27, -.55))
        ax.set_title(title, fontsize=6.9, weight='bold', x=.578, loc='center', pad=5)
        ax.set_yticks(Y, LEVELS if col == 0 else ['']*len(Y), fontsize=6.15)
        ax.tick_params(axis='y', length=0, pad=3)
        ax.set_xticks(range(0, 101, 25), [f'{v}%' for v in range(0,101,25)], fontsize=5.9)
        ax.tick_params(axis='x', pad=2)
        if col == 0:
            for label, y in [('Age',1.50), ('Sex',4.86), ('Education',7.72)]:
                ax.text(-33,y,label,rotation=90,fontsize=6.05,weight='bold',va='center',ha='center')
        ax.text(109.3,-.95,'AUC',fontsize=6.4,weight='bold',va='bottom',ha='center',clip_on=False)
        panels.append({'title': ax.get_title(), 'axes': ax.get_position().bounds,
                       'n': int(counts[name])})
        for y, key in zip(Y, ROWS):
            key3 = (name, *key)
            source = groups.loc[key3]
            if source.status == 'estimated':
                offset = 0.
                for k in KEYS:
                    v = 100*source['share_'+k]
                    hatch = source['available_'+k] == 0
                    opts = UNOBSERVED if hatch else dict(edgecolor='none', linewidth=0)
                    p = ax.barh(y, v, left=offset, height=.76, facecolor=colors[k], **opts)[0]
                    if p.get_hatch() == '////':
                        hatches.append((*key3, k))
                    if v >= 10:
                        pct = f'{v:.1f}%'
                        artist = ax.text(offset+v/2, y, pct, ha='center', va='center',
                                         fontsize=5.2, color='#0A0B10')
                        # Only the narrowest segment needs horizontal type fitting.
                        text_width = renderer.get_text_width_height_descent(pct, prop, False)[0]
                        bar_width = ax.bbox.width*v/100
                        fit = min(1., .925*bar_width/text_width)
                        if fit < 1:
                            artist._compress_x = fit
                        ratios.append((artist,fit,text_width,bar_width))
                    offset += v
                bars.append(offset)
            else:
                quiet = ax.barh(y,100,height=.76,**WITHHELD)[0]
                suppressed.append(key3)
            # The tile is intentionally outside the SHAP availability branch.
            auc = source.auc
            good = pd.notna(auc)
            tile_color = cmap((auc-.5)/.4) if good else '#F2F3F4'
            ax.add_patch(Rectangle((103,y-.38),12.6,.76,facecolor=tile_color,
                                   clip_on=False,edgecolor='#636469',lw=.33,gid='auc_'+name+'_'+key[0]+'_'+key[1].replace('+','plus')))
            label = str(Decimal(str(auc)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)) if good else '–'
            tiles[key3] = ax.text(109.3,y,label,ha='center',va='center',fontsize=5.8,
                                 color='#090914',clip_on=False).get_text()
    entries = _key(fig, style, cmap, columns[2])
    n_tiles = sum(x != '–' for x in tiles.values())
    mhas = tiles['MHAS', 'education', '2']
    empty = [' / '.join(k) for k,v in tiles.items() if v == '–']
    check([p['title'] for p in panels] == list(TITLES.values()) and
          len(bars) == 44 and all(abs(v-100)<5e-10 for v in bars)
          and len(suppressed) == 1 and suppressed[0] == ('MHAS','education','2'),
          'Figure 4: five positions, 44 complete bars, and MHAS middle education suppression')
    check(n_tiles == 43 and len(empty) == 2 and mhas == '0.70' and
          tiles['MHAS','age','85+'] == tiles['CHARLS','age','85+'] == '–',
          'Figure 4: AUC labels counted on rendered tiles, including 0.70 for MHAS middle education')
    check(len(hatches)==9 and all(k[0]=='ELSA' and k[-1]=='extreme' for k in hatches),
          'Figure 4: nine plotted ELSA extreme response hatches')
    check(len(ratios)==89 and all(a.get_fontsize()==5.2 and .6<=r<=1 and r*w<bar
                                  for a,r,w,bar in ratios),
          'Figure 4: 89 qualifying in-bar percentages, 5.2 pt each, fitted within their segments')
    muted = dict(face=mpl.colors.to_hex(quiet.get_facecolor()).upper(),
                 edge=mpl.colors.to_hex(quiet.get_edgecolor()).upper(),
                 hatch=quiet.get_hatch(), height=round(float(quiet.get_height()),6),
                 width=float(quiet.get_width()), text_count=sum(
                     0 <= t.get_position()[0] <= 100 and abs(t.get_position()[1]-Y[7])<.38
                     for t in quiet.axes.texts))
    check(muted == dict(face='#ECEEF2',edge='#CFD5DF',hatch='/////',height=.76,width=100.,text_count=0)
          and entries[-1][0].get_edgecolor()==quiet.get_edgecolor()
          and entries[-1][0].get_facecolor()==quiet.get_facecolor(),
          'Figure 4: silent MHAS band and matching five-slash legend key', measured=muted)
    check(all(all(bad not in t.get_text() for bad in
                  ['†','Pooled test sets','Israel','Not reported','Available estimates'])
              for t in fig.findobj(Text)), 'Figure 4: clean v2.1 text and no dagger characters')
    return dict(auc_labels={' / '.join(k):v for k,v in tiles.items()},sheet='five_cohorts', input_rows=len(groups)+len(counts), panels=panels,
                     overall_n=int(counts.sum()), reported_auc_count=n_tiles, mhas_middle_auc=float(mhas),
                     mhas_middle_auc_display=mhas, unreported_auc=empty, suppressed_shares=suppressed,
                     released_bars=len(bars), elsa_extreme_hatched=len(hatches), dagger_count=0,
                     withheld_stratum=muted, legend_labels=[t.get_text() for p,t in entries],
                     legend_font_pt=6.3, percent_label_count=len(ratios), percent_fontsize_pt=5.2,
                     narrow_percentages_horizontally_fitted=sum(int(r<1) for _,r,_,_ in ratios),
                     minimum_horizontal_scale=float(min(r for _,r,_,_ in ratios)))


