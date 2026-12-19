"""In-memory T1 BDR ROC and precision–recall curves from the frozen CHARLS scores.

Only the caller inside old_source.frozen may use build(). The caller must encrypt
the private CSV locally and review the three display files before any release.
No threshold, prediction, participant key or individual label is serialized.
"""
import csv
from io import BytesIO, StringIO

import numpy as np

from old_source import FAMILIES, _align, _areas, _check_areas, _need


BASE = "T1_frozen_roc_pr"
LAYERS = ("affect", "somatic", "person_raw", "person_calibrated")
# Table labels, line colour, line style, width. Draw the almost identical
# personal curves as a solid stroke and a narrower contrasting dashed stroke.
STYLE = (
    ("Affective items", "Questionnaire", "#0B8073", "-", 1.12),
    ("Somatic items", "Questionnaire", "#BB4D20", (0, (2.6, 1.6)), 1.12),
    ("Mean of available forms", "Individual", "#204C89", "-", 1.48),
    ("Calibrated mean", "Individual", "#A43880", (0, (5.2, 2.4)), 1.08),
)
INK, MUTED, RULE = "#172B40", "#40556A", "#CDD7E0"


def _curves(y, p):
    """Original t1_curves_local.curves convention, with AP cross-check.

    Scores descend. Ties enter together. The initial no-positive point is
    (FPR=0, TPR=0, precision=1). The final point predicts everyone positive.
    """
    from sklearn.metrics import average_precision_score

    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    _need(y.ndim == 1 and y.shape == p.shape and np.isin(y, [0, 1]).all(), "CURVE_OUTCOME")
    _need(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "CURVE_PROBABILITY")
    npos = int(y.sum())
    nneg = len(y) - npos
    _need(min(npos, nneg) > 0, "CURVE_CLASS")
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    fp = ends + 1 - tp
    fpr = np.r_[0., fp / nneg]
    tpr = np.r_[0., tp / npos]
    precision = np.r_[1., tp / (ends + 1)]
    auroc = float(np.dot(np.diff(fpr), (tpr[:-1] + tpr[1:]) * .5))
    # AP is a sum over recall increments, never a trapezoid over PR points.
    ap = float(np.dot(np.diff(tpr), precision[1:]))
    _need(abs(ap - average_precision_score(y, p)) < 1e-12, "CURVE_AP")
    return dict(fpr=fpr, tpr=tpr, recall=tpr, precision=precision, auroc=auroc, ap=ap)


def _collect(old):
    _need(isinstance(old, dict) and old.get("_active") is True, "T1_LOCK_CLOSED")
    cn, labels = old["cn"], old["labels"]
    pred = _align(cn, old["pred"])
    _need(cn.db.eq("CHARLS").all() and len(cn) == 7169 and len(labels) == 3589
          and tuple(int(cn.family.eq(f).sum()) for f in FAMILIES) == (3583, 3586),
          "CURVE_SCOPE")
    areas = _areas(cn, pred, labels)
    _check_areas(areas)
    _need(set(areas) == set(old["auroc"])
          and all(abs(v - old["auroc"][k]) <= 1e-12 for k, v in areas.items()), "CURVE_ANCHOR")
    ordered = pred.set_index(["person", "family"], verify_integrity=True).sort_index()
    by = ordered.groupby(level="person")
    vectors = [ordered.xs(f, level="family").raw_p2 for f in FAMILIES]
    vectors += [by.raw_p2.mean(), by.person_p2.first()]
    curves = {}
    for k, score in zip(LAYERS, vectors):
        _need(score.index.is_unique, "CURVE_PEOPLE")
        y = labels.loc[score.index].eq(2).to_numpy(dtype=int)
        result = _curves(y, score.to_numpy(dtype=float))
        _need(abs(result["auroc"] - areas[k]) <= 1e-12, "CURVE_AUROC")
        curves[k] = result
    # The mean questionnaire AUROC is a scalar contrast, with no score vector.
    return curves


def _points(curves):
    data = StringIO(newline="")
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(("layer", "fpr", "tpr", "recall", "precision"))
    for key in LAYERS:
        r = curves[key]
        for row in zip(r["fpr"], r["tpr"], r["recall"], r["precision"]):
            writer.writerow((key, *map(float, row)))
    return data.getvalue().encode("utf-8-sig")


def _fmt(x):
    return f"{round(float(x) / .001) * .001:.3f}"


def _summary(curves):
    data = StringIO(newline="")
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(("model", "source", "layer", "auroc", "ap"))
    for k in LAYERS:
        writer.writerow(("T1_BDR", "CHARLS", k, _fmt(curves[k]["auroc"]), _fmt(curves[k]["ap"])))
    return data.getvalue().encode("utf-8-sig")


def _display(x, y):
    # A 0.005 grid is approximately one point on these axes. Strip repeated
    # vertices so the editable PDF does not embed the exact private paths.
    points = np.rint(np.column_stack((x, y)) * 200).astype(int)
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    return (points[keep] / 200.).T


def _render(curves, dpi=450):
    # No pyplot, display server or global style changes. TrueType PDF text
    # and vector linework stay editable in a scientific figure editor.
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    options = {"font.family": "DejaVu Sans", "font.size": 8, "text.usetex": False,
               "pdf.fonttype": 42, "ps.fonttype": 42, "path.simplify": False,
               "axes.unicode_minus": False, "savefig.bbox": None}
    with mpl.rc_context(options):
        fig = Figure(figsize=(7.15, 6.20), dpi=100, facecolor="white")
        FigureCanvasAgg(fig)

        def text(x, y, label, size=8, color=INK, weight="normal", ha="left"):
            fig.text(x, y, label, color=color, fontsize=size, fontweight=weight,
                     ha=ha, va="center")

        def rule(x1, x2, y, color=RULE, width=.55, style="-"):
            line = Line2D([x1, x2], [y, y], color=color, lw=width, linestyle=style,
                          solid_capstyle="butt", transform=fig.transFigure)
            fig.add_artist(line)

        text(.055, .954, "Frailty discrimination in CHARLS", 13, weight="bold")
        text(.954, .954, "T1 BDR   /   INTERNAL REVIEW", 7.4, MUTED, "bold", "right")
        rule(.055, .954, .919, INK, .8)
        axes = []
        for x, title, xlabel, ylabel in (
            (.088, "a   ROC", "False positive rate", "True positive rate"),
            (.577, "b   Precision–recall", "Recall", "Precision"),
        ):
            text(x, .872, title, 10, weight="bold")
            ax = fig.add_axes([x, .394, .376, .434])
            axes.append(ax)
            ax.set_xlim(-.01, 1.01)
            ax.set_ylim(-.01, 1.01)
            ticks = np.linspace(0., 1., 6)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xlabel(xlabel, color=INK, labelpad=4)
            ax.set_ylabel(ylabel, color=INK, labelpad=4)
            ax.tick_params(axis="both", colors=MUTED, length=2.4, width=.6, labelsize=7, pad=3)
            ax.set_axisbelow(True)
            ax.grid(color="#E4EAF0", lw=.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("bottom", "left"):
                ax.spines[side].set_color(MUTED)
                ax.spines[side].set_linewidth(.65)

        axes[0].plot([0, 1], [0, 1], color="#8998A7", lw=.75, ls=(0, (3, 3)))
        for k, (_, _, color, style, width) in zip(LAYERS, STYLE):
            r = curves[k]
            kw = dict(color=color, lw=width, ls=style, solid_capstyle="round")
            axes[0].plot(*_display(r["fpr"], r["tpr"]), **kw)
            axes[1].step(*_display(r["recall"], r["precision"]), where="pre", **kw)

        for x, label, ha in ((.139, "Score", "left"), (.512, "Unit", "left"),
                             (.805, "AUROC", "right"), (.939, "AP", "right")):
            text(x, .283, label, 8, MUTED, "bold", ha)
        rule(.055, .954, .262, INK, .65)
        for i, (k, (label, unit, color, style, width)) in enumerate(zip(LAYERS, STYLE)):
            y = .239 - .044 * i
            rule(.065, .122, y, color, width, style)
            text(.139, y, label)
            text(.512, y, unit, color=MUTED)
            text(.805, y, _fmt(curves[k]["auroc"]), ha="right")
            text(.939, y, _fmt(curves[k]["ap"]), ha="right")
            rule(.055, .954, y - .022)
        text(.055, .055, "AP is average precision, weighted by increments in recall. The ROC diagonal indicates chance.", 7.1, MUTED)
        text(.055, .027, "Coordinates are rounded for display. All metrics use the full empirical curves.", 7.1, MUTED)
        pdf, png = BytesIO(), BytesIO()
        try:
            fig.savefig(pdf, format="pdf", facecolor="white",
                        metadata={"Title": "CHARLS T1 BDR curves for internal review",
                                  "Creator": "T1 BDR", "CreationDate": None})
            fig.savefig(png, format="png", dpi=dpi, facecolor="white")
            return pdf.getvalue(), png.getvalue()
        finally:
            fig.clear()


def build(old):
    """Return (encrypted-storage-only inputs, local review files) as name→bytes."""
    curves = _collect(old)
    pdf, png = _render(curves)
    private = {BASE + "_points.csv": _points(curves)}
    review = {BASE + "_summary.csv": _summary(curves), BASE + ".pdf": pdf, BASE + ".png": png}
    return private, review
