"""Figure 4b. Bézier segments join released observations only. No new threshold estimates."""
from common_v6 import *
from matplotlib.path import Path as Curve
from matplotlib.patches import PathPatch
from matplotlib.collections import LineCollection
from matplotlib.ticker import FormatStrFormatter
from scipy.interpolate import PchipInterpolator
from scipy import __version__ as SCIPY_VERSION

# Configuration from the v2.1 order. The last item is the expected released count.
PANELS = (
    ('HRS', 'HRS · US', 0, 15),
    ('ELSA', 'ELSA · England', 1, 13),
    ('SHARE', 'SHARE · Europe', 3, 54),
    ('MHAS', 'MHAS · Mexico', 4, 44),
    ('CHARLS', 'External CHARLS · China', 5, 52),
)
XLIM, YLIM = (-.013, .718), (-.035, 1.045)
MODEL, ALL, NONE = '#E15A56', '#94989E', '#1A1C22'
MARKS = ('#6B4C9A', '#2E6F9E', '#2B7A78', '#D9822B', '#3FA7B8')
DASH = (0, (4.2, 2.8))


def load_panels():
    d = table('C9_dca.csv')
    t = table('C9_threshold.csv')
    forms = table('C9_selected_forms.csv').set_index('source', verify_integrity=True)
    anchors = table('A4_representative_forms.csv').set_index('source', verify_integrity=True)
    sources = [item[0] for item in PANELS]
    check(set(forms.index) == set(anchors.index) == set(sources)
          and forms.loc[sources, 'questionnaire'].equals(anchors.loc[sources, 'questionnaire']),
          'Fig4b: identical representative forms across C9 and A4')
    d = d.loc[d.primary_panel & d.risk_threshold.between(.01, .70)]
    t = t.loc[t.primary_panel]
    for z in (d, t, anchors.reset_index()):
        check(set(z.source) == set(sources) and z.unit.eq('questionnaire').all()
              and z.scope.eq('source').all() and z.model.eq('AUX_BDR').all()
              and z.group.eq(z.source).all() and z.primary_panel.all()
              and z.questionnaire.eq(z.source.map(forms.questionnaire)).all(),
              'Fig4b: representative source, questionnaire, model and panel identity')
    check(len(d) == 350 and d.status.eq('reported').sum() == 178
          and d.status.eq('suppressed').sum() == 172,
          'Fig4b: 350 cohort thresholds, 178 released and 172 suppressed')
    vals = ['NB', 'assess_all', 'assess_none', 'sNB', 'all_sNB', 'none_sNB']
    check(d.loc[d.status.eq('suppressed'), vals].isna().all().all()
          and np.isfinite(d.loc[d.status.eq('reported'), vals].to_numpy()).all(),
          'Fig4b: empty suppressed cells, finite released knots')
    ref_targets = None
    data = {}
    for source, _, _, n in PANELS:
        panel = d.loc[d.source.eq(source)].sort_values('risk_threshold')
        check(np.array_equal(panel.risk_threshold.to_numpy(), np.arange(1, 71) / 100),
              f'Fig4b {source}: unique complete threshold grid')
        g = panel.loc[panel.status.eq('reported')].copy()
        check(len(g) == n and g.none_sNB.eq(0).all() and g.risk_threshold.is_unique
              and g.risk_threshold.is_monotonic_increasing,
              f'Fig4b {source}: released knot count and zero reference')
        row = anchors.loc[source]
        point = g.loc[g.risk_threshold.eq(row.risk_threshold), vals].to_numpy(float)
        check(row.risk_threshold == .50 and point.shape == (1, 6)
              and np.allclose(point[0], row[vals].to_numpy(float), atol=1e-12, rtol=0),
              f'Fig4b {source}: A4 and C9 identical net benefits at the 0.50 anchor')
        target = t[t.source.eq(source)].sort_values('dev_miss')[['dev_miss', 'risk_threshold']]
        check(target.shape == (5, 2) and np.array_equal(target.dev_miss, np.arange(1, 6)/20)
              and np.array_equal(target.risk_threshold, [.3789, .4629, .5130, .5600, .5984]),
              f'Fig4b {source}: five development targets and cutoffs')
        if ref_targets is None:
            ref_targets = target.to_numpy()
        check(np.array_equal(target.to_numpy(), ref_targets), f'Fig4b {source}: shared development targets')
        data[source] = (g, int(panel.status.eq('suppressed').sum()), forms.loc[source, 'questionnaire'])
    return data, ref_targets


# Adopted from redraw_fig5_ref.py. Preserve model and model-minus-all shapes,
# then recover the assess-all path using the difference of the control points.
def bez(y, x):
    slopes = PchipInterpolator(x, y, extrapolate=False).derivative()(x)
    dx = np.diff(x) / 3
    return np.c_[y[:-1], y[:-1] + dx*slopes[:-1], y[1:] - dx*slopes[1:], y[1:]]


def paths(g, source):
    x, y, a = g[['risk_threshold', 'sNB', 'all_sNB']].to_numpy().T
    dx = np.diff(x) / 3
    xs = np.c_[x[:-1], x[:-1]+dx, x[1:]-dx, x[1:]]
    model = bez(y, x)
    diff = bez(y-a, x)
    ref = model - diff
    checks = {}
    for label, arr, b in [('model', model, y), ('model_minus_all', diff, y-a), ('assess_all', ref, a)]:
        err = max(np.max(abs(arr[:, 0]-b[:-1])), np.max(abs(arr[:, -1]-b[1:])))
        # Analytical nonnegativity criterion for a signed quadratic Bernstein
        # derivative on the full unit interval, including flat segments.
        change = np.diff(arr, axis=1)
        u, v, w = (np.sign(np.diff(b))[:, None] * change).T
        margin = min(u.min(), w.min(), (v + np.sqrt(np.maximum(u*w, 0))).min())
        flat_max = np.max(abs(change[np.diff(b)==0]), initial=0.)
        check(err <= 1e-12 and margin >= -1e-11 and flat_max < 1e-11,
              f'Fig4b {source} {label}: exact knot and signed derivative conditions')
        checks[label] = dict(monotonicity='PASS', segments=len(dx), max_knot_error=float(err),
                             min_derivative_margin=float(margin), flat_max_change=float(flat_max))

    def make(mat):
        def coords(z):
            return np.r_[z[0, 0], z[:, 1:].ravel()]
        return Curve(np.c_[coords(xs), coords(mat)], [Curve.MOVETO] + [Curve.CURVE4]*3*len(dx))
    return make(model), make(ref), checks


def draw_panel(ax, source, title, g, targets, left, bottom):
    model, ref, derivatives = paths(g, source)
    ax.set(xlim=XLIM, ylim=YLIM, xticks=np.arange(8)/10, yticks=np.arange(6)/5)
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.grid(lw=.36, color='#E8EAED')
    ax.set_axisbelow(True)
    ax.tick_params(labelleft=left, labelbottom=bottom, length=3 if bottom else 0,
                   labelsize=6.3, labelrotation=0, width=.52, pad=3)
    ax.tick_params(axis='y', length=3 if left else 0)
    ax.spines['left'].set_visible(left)
    ax.spines['bottom'].set_visible(bottom)
    ax.set_title(title, fontsize=7., fontweight='bold', pad=6.4, loc='center')
    if left:
        ax.set_ylabel('Standardized net benefit', labelpad=4)
    if bottom:
        ax.set_xlabel('Frailty risk threshold', labelpad=3.5)
    for (_, threshold), color in zip(targets, MARKS):
        ax.axvline(threshold, ymin=-YLIM[0]/(YLIM[1]-YLIM[0]), color=color, lw=.68, ls=DASH, zorder=1.8)
    ax.plot([.01, .70], [0., 0.], color=NONE, lw=.82, solid_capstyle='butt', zorder=2.1)
    gray = ax.add_patch(PathPatch(ref, fill=False, lw=.90, edgecolor=ALL, capstyle='round',
                                 joinstyle='round', clip_on=True, zorder=3))
    ax.add_patch(PathPatch(model, fill=False, lw=1.20, edgecolor=MODEL, capstyle='round',
                           joinstyle='round', zorder=3.1))
    bounds = ax.transData.inverted().transform(gray.get_clip_box().get_points())
    check(gray.get_clip_on() and np.allclose(bounds.T, [XLIM, YLIM], rtol=0, atol=1e-10),
          f'Fig4b {source}: assess-all clipped exactly at the axes limits')
    check(tuple(ax.get_ylim()) == YLIM and tuple(ax.get_xlim()) == XLIM and
          np.array_equal(ax.get_yticks(), np.arange(6)/5) and np.array_equal(ax.get_xticks(), np.arange(8)/10)
          and all(t.get_rotation() == 0 for t in ax.get_yticklabels())
          and len(ax.lines) == 6 and all(a.get_marker() == 'None' for a in ax.lines)
          and all(min(a.get_ydata()) >= 0 for a in ax.lines),
          f'Fig4b {source}: limits, ticks and unmarked strategies')
    return dict(derivatives=derivatives, gray_clip_y=round(float(bounds[0, 1]), 9),
                gray_clip_on=gray.get_clip_on())


def legend_panel(ax, targets):
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    for y, title in ((.966, 'Decision strategies'), (.528, 'Missed-case targets in development')):
        ax.text(.061, y, title, va='center', fontsize=7, weight='bold')
    for y, text, color, width in ((.859, 'Model-guided assessment', MODEL, 1.2),
                                  (.764, 'Assess all', ALL, .90), (.669, 'Assess none', NONE, .82)):
        ax.plot([.065, .225], [y, y], color=color, lw=width)
        ax.text(.265, y, text, va='center', fontsize=6.6)
    for i, ((tol, _), col) in enumerate(zip(targets, MARKS)):
        y = .421 - i*.095
        ax.plot([.065, .225], [y, y], ls=DASH, lw=.68, color=col)
        ax.text(.265, y, f'{tol:.0%}', va='center', fontsize=6.6)


def draw(fig,columns,frame_width):
    panels, targets = load_panels()
    axes = [box(fig,columns[i%3],107.05 + (i//3)*39.65,frame_width,31.25) for i in range(6)]
    checks = {}
    for source, title, i, _ in PANELS:
        g, suppressed, form = panels[source]
        axes[i].set_gid('b_'+source)
        details = draw_panel(axes[i], source, title, g, targets, i%3 == 0, i >= 3)
        checks[source] = dict(knots=g[['risk_threshold','sNB','all_sNB']].to_numpy().tolist(), title=title, questionnaire=form, reported=len(g),
                              suppressed=suppressed, **details)
    legend_panel(axes[2], targets)
    n_collections = sum(len(ax.findobj(match=LineCollection)) for ax in axes)
    check(n_collections == 0 and all(not ax.collections for ax in axes),
          'Fig4b: no rug ticks or line collections in the five panels or legend')
    check(len(axes[2].lines) == 8 and len(axes[2].texts) == 10,
          'Fig4b: three strategies, five development targets and two legend headings')
    released = sum(c['reported'] for c in checks.values())
    suppressed = sum(c['suppressed'] for c in checks.values())
    check(released == 178 and suppressed == 172, 'Fig4b: 178 released knots and 172 suppressions')
    return dict(cohorts=checks, xlim=XLIM, ylim=YLIM, bezier_monotonicity='PASS',
                     released_thresholds=released, suppressed_thresholds=suppressed,
                     rug_linecollection_count=n_collections, gray_clip=YLIM[0],
                     gray_clip_on=all(c['gray_clip_on'] for c in checks.values()),
                     targets={f'{tol:.0%}': float(cut) for tol, cut in targets},
                     scipy_version=SCIPY_VERSION)


