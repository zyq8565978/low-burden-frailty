"""In-memory Fig. 3/4 rendering for a single model and non-sampled panels.

Each row must be one participant in that panel. Supply all four arrays in
matching order with phi in probability units. The caller must align AUCs to
the same panel, scoring rule and eligibility set, applying outcome support
and household checks before passing them. A pooled panel (pooled=True) only
appears in Fig. 3. An optional x_note describes any panel-specific colour
summary such as a person's mean of available form values.

These are local review outputs. Marginal disclosure checks operate within
each panel. Exact n and plots still require review across overlapping panels.
"""
from io import BytesIO
from textwrap import wrap

import numpy as np
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


SEVEN = ("asinmiss", "extreme", "logresvar", "mdistance", "gnorm", "lz", "u3")
LABEL = ("Item non-response", "Extreme response", "Residual variation",
         "Response distance", "Guttman errors", "Person-fit (lz)", "Person-fit (U3)")
LEVELS = {"age": ("50-64", "65-74", "75-84", "85+"),
          "sex": ("1", "2"), "education": ("1", "2", "3")}
ROWS = [(a, l) for a in LEVELS for l in LEVELS[a]]
TICKS = ("50–64 y", "65–74 y", "75–84 y", "≥85 y", "Male", "Female",
         "Low educ.", "Mid educ.", "High educ.")
ORDER = (3, 1, 2, 5, 4, 6, 0)
PALETTE = ("#C2B7A3", "#EFAD4D", "#65C0D2", "#37588C",
           "#9081BD", "#2B8073", "#D97367")
INK, MUTED, RULE, NA = "#172B40", "#40556A", "#CCD6DE", "#929AA3"
VALUE = LinearSegmentedColormap.from_list(
    "indigo_gold", ["#322563", "#734492", "#C24F75", "#E8833F", "#F7BD46"])
AUC = LinearSegmentedColormap.from_list("auc", ["#F5F5F3", "#A2C7CE", "#15516D"])
WIDTH = 7.15
DPI = 450


def _data(panel):
    p = {"title": str(panel["title"]), "pooled": bool(panel.get("pooled", False)),
         "x_note": str(panel.get("x_note") or ""), "auc": {}}
    if not p["title"].strip() or "\n" in p["title"]:
        raise ValueError("A short panel title is required")
    for k in ("phi", "x", *LEVELS):
        p[k] = np.asarray(panel[k], dtype=float)
    if p["phi"].ndim != 2 or p["phi"].shape[1] != 7:
        raise ValueError("Expected seven signed SHAP columns")
    n = len(p["phi"])
    if n < 10 or p["x"].shape != (n, 7) or any(p[a].shape != (n,) for a in LEVELS):
        raise ValueError("Panel size, group vector or input matrix is invalid")
    if not np.isfinite(p["phi"]).all() or np.max(np.abs(p["phi"])) > 1 + 1e-8:
        raise ValueError("Invalid SHAP contributions in probability units")
    if any(np.isinf(p[k]).any() for k in ("x", *LEVELS)):
        raise ValueError("Unexpected infinite input")
    if np.any(p["age"] < 50):
        raise ValueError("Age outside the study eligibility range")
    for a in ("sex", "education"):
        if not np.isin(p[a][np.isfinite(p[a])], np.array(LEVELS[a], float)).all():
            raise ValueError("Unknown subgroup code")
    for key, value in (panel.get("auc") or {}).items():
        if key not in ROWS and key != ("overall", "all"):
            raise ValueError("Unknown AUROC stratum")
        if value is not None:
            if not 0 <= float(value) <= 1:
                raise ValueError("Invalid AUROC")
            p["auc"][key] = float(value)
    return p


def _masks(p):
    age = p["age"]
    thresholds = (49, 64, 74, 84, np.inf)
    for i, key in enumerate(ROWS):
        if key[0] == "age":
            yield key, (age > thresholds[i]) & (age <= thresholds[i + 1])
        else:
            yield key, p[key[0]] == int(key[1])


def _release(basis, mask):
    """No linear contrast of reported margins may isolate <10 people.

    Deleting fewer than ten observations must leave the rank unchanged.
    A rank loss only occurs after removing whole, repeated row patterns.
    Frequent patterns alone usually give the full-rank certificate.
    """
    design = np.column_stack([*basis, mask]).astype(float)
    rank = np.linalg.matrix_rank(design)
    if rank == len(basis):
        return True
    z, w = np.unique(design, axis=0, return_counts=True)
    strong = z[w >= 10]
    if not (strong.size and np.linalg.matrix_rank(strong) == rank):
        weak = np.flatnonzero(w < 10)
        keep = np.ones(len(z), bool)
        # Conservative stop if an unusually sparse panel has too many subsets.
        checks = 0

        def robust(first, left):
            nonlocal checks
            for j in range(first, len(weak)):
                i = weak[j]
                if w[i] > left:
                    continue
                keep[i] = False
                checks += 1
                if (checks > 4096 or np.linalg.matrix_rank(z[keep]) < rank or
                        not robust(j + 1, left - w[i])):
                    return False
                keep[i] = True
            return True

        if not robust(0, 9):
            return False
    basis.append(mask)
    return True


def _summary(p):
    all_rows = ("overall", "all")
    masks = {all_rows: np.ones(len(p["phi"]), bool), **dict(_masks(p))}
    basis = [masks[all_rows]]
    released = {all_rows: "estimated"}
    for axis in LEVELS:
        for key in sorted((k for k in ROWS if k[0] == axis), key=lambda k: -masks[k].sum()):
            if masks[key].sum() < 10:
                released[key] = "insufficient_or_empty"
            elif _release(basis, masks[key]):
                released[key] = "estimated"
            else:
                released[key] = "complementary_suppression"
    rows = {}
    for key, m in masks.items():
        row = {"title": p["title"], "axis": key[0], "level": key[1],
               "status": released[key], "n": None, "auc": None}
        values = shares = [None] * 7
        if released[key] == "estimated":
            values = np.abs(p["phi"][m]).mean(axis=0).tolist()
            row["n"] = int(m.sum())
            if row["n"] >= 20:
                row["auc"] = p["auc"].get(key)
            if sum(values):
                shares = [v / sum(values) for v in values]
            else:
                row["status"] = "zero_total"
        for k, v, s in zip(SEVEN, values, shares):
            row["mean_abs_" + k] = v
            row["share_" + k] = s
        rows[key] = row
    return rows


def _swarm(values, lo, hi, bins, rng):
    """Stack neighbouring values vertically. The x coordinates never move."""
    group = np.clip(((values - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)
    counts = np.bincount(group, minlength=bins)
    order = np.lexsort((rng.random(len(values)), group))
    r = np.empty(len(order), float)
    r[order] = np.arange(len(order))
    r -= (counts.cumsum() - counts)[group]
    density = counts[group]
    # Square-root scaling keeps tails visible in the presence of mass at zero.
    return 0.38 * (2 * r + 1 - density) / np.sqrt(density * counts.max())


def _colour(values):
    valid = np.isfinite(values)
    out = np.broadcast_to(to_rgb(NA), (len(values), 3)).copy()
    if valid.any():
        observed = values[valid]
        lo, hi = np.quantile(observed, [0.05, 0.95])
        if lo == hi:
            lo, hi = observed.min(), observed.max()
        scale = (observed - lo) / (hi - lo) if hi > lo else np.full(len(observed), 0.5)
        out[valid] = VALUE(np.clip(scale, 0, 1))[:, :3]
    return out


def _canvas(height):
    fig = Figure(figsize=(WIDTH, height), dpi=100)
    FigureCanvasAgg(fig)
    return fig


def _txt(fig, x, y, text, size=7, **kw):
    return fig.text(x / WIDTH, 1 - y / fig.get_figheight(), text, fontsize=size,
                    color=kw.pop("color", INK), va="center", **kw)


def _axes(fig, x, top, w, h):
    height = fig.get_figheight()
    return fig.add_axes([x / WIDTH, 1 - (top + h) / height, w / WIDTH, h / height])


def _key(fig, x, y, colour="#ffffff", hatch=None, w=0.125, h=0.10):
    height = fig.get_figheight()
    fig.add_artist(Rectangle((x / WIDTH, 1 - (y + h / 2) / height),
                             w / WIDTH, h / height, transform=fig.transFigure,
                             facecolor=colour, edgecolor=MUTED if hatch else "none",
                             linewidth=0.4, hatch=hatch))


def _gradient(fig, x, y, width, colour):
    ax = _axes(fig, x, y - 0.036, width, 0.072)
    ax.imshow(np.linspace(0, 1, 256)[None], cmap=colour, aspect="auto",
              interpolation="nearest", vmin=0, vmax=1)
    ax.set_axis_off()


def _panel_title(fig, i, x, y, width, title):
    _txt(fig, x, y, chr(97 + i), 10, weight="bold")
    artist = _txt(fig, x + 0.21, y, title, 8.2, weight="bold")
    extent = artist.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    if extent > width - 0.23:
        size = 8.2 * (width - 0.23) / extent
        if size < 5.8:
            raise ValueError("Shorten the panel title to fit the printed figure")
        artist.set_fontsize(size)


def _base(ax):
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.spines["bottom"].set_linewidth(0.55)
    ax.tick_params(axis="x", colors=MUTED, labelsize=6.4, length=2.3, width=0.5, pad=2)
    ax.tick_params(axis="y", colors=INK, labelsize=6.6, length=0, pad=4)


def _figure3(panels):
    cols = 2 if len(panels) >= 4 else 1
    count = (len(panels) + cols - 1) // cols
    stride = 2.36
    notes = [f"{chr(97 + i)}   {p['x_note']}" for i, p in enumerate(panels) if p["x_note"]]
    notes = [line for note in notes for line in wrap(note, 121)]
    top = 0.47
    end = top + count * stride
    fig = _canvas(end + 0.40 + 0.146 * len(notes))
    _txt(fig, 0.08, 0.17, "Response indicator value", 7.6, weight="bold")
    _txt(fig, 1.75, 0.17, "Low")
    _gradient(fig, 2.03, 0.17, 1.12, VALUE)
    _txt(fig, 3.23, 0.17, "High")
    _key(fig, 3.76, 0.17, NA)
    _txt(fig, 3.95, 0.17, "Unavailable")
    _txt(fig, WIDTH - 0.08, 0.17, "Each dot represents one participant", 6.5,
         color=MUTED, ha="right")
    for i, p in enumerate(panels):
        x0 = 0.08 + (i % cols) * WIDTH / cols
        y0 = top + (i // cols) * stride
        panel_w = WIDTH / cols - 0.17
        _panel_title(fig, i, x0, y0, panel_w, p["title"])
        left = 1.03
        ax = _axes(fig, x0 + left, y0 + 0.15, panel_w - left - 0.07, 1.76)
        _base(ax)
        phi = p["phi"] * 100
        order = np.argsort(-np.abs(phi).mean(axis=0), kind="stable")
        lo, hi = min(phi.min(), 0.), max(phi.max(), 0.)
        pad = 0.045 * (hi - lo) if hi > lo else 0.1
        lo, hi = lo - pad, hi + pad
        ax.set(xlim=(lo, hi), ylim=(6.55, -0.55))
        ax.set_yticks(range(7), labels=[LABEL[j] for j in order])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5 if cols == 2 else 8))
        ax.axvline(0, color="#596B7B", lw=0.7, zorder=1)
        ax.grid(axis="y", color=RULE, linestyle=(0, (1, 2)), linewidth=0.45, zorder=0)
        rng = np.random.default_rng(130021 + i)
        stacks, colours = [], []
        for row, j in enumerate(order):
            stacks.append(row + _swarm(phi[:, j], lo, hi, 145 if cols == 2 else 260, rng))
            colours.append(_colour(p["x"][:, j]))
        # The permutation randomises drawing order only. Every row is retained.
        idx = rng.permutation(phi.size)
        ax.scatter(phi[:, order].T.ravel()[idx], np.concatenate(stacks)[idx],
                   color=np.concatenate(colours)[idx], s=1.15 if cols == 2 else 1.8,
                   alpha=0.65, edgecolors="none", rasterized=True, zorder=3)
    _txt(fig, WIDTH / 2, end, "SHAP value for predicted frailty probability (percentage points)",
         7.4, ha="center", weight="bold")
    _txt(fig, WIDTH / 2, end + 0.17,
         "Indicators are ranked by mean absolute SHAP value. The colour scale is specific to each indicator and panel.",
         size=6.4, color=MUTED, ha="center")
    for j, line in enumerate(notes):
        _txt(fig, 0.09, end + 0.33 + j * 0.146, line, 6.2, color=MUTED)
    return fig


def _text_colour(colour):
    c = np.asarray(to_rgb(colour))
    linear = np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return "#071425" if linear @ [0.2126, 0.7152, 0.0722] > 0.20 else "white"


def _figure4(results):
    n = len(results)
    cols = 2 if n >= 4 else 1
    count = (n + cols - 1) // cols
    stride = 2.66
    top = 0.65
    end = top + count * stride
    has_auc = any(rows[k]["auc"] is not None for _, rows in results for k in ROWS)
    fig = _canvas(end + (0.60 if has_auc else 0.40))
    for i, j in enumerate([*ORDER, None]):
        x = 0.09 + (i % 4) * WIDTH / 4
        y = 0.15 + (i // 4) * 0.205
        if j is None:
            _key(fig, x, y, hatch="////")
            _txt(fig, x + 0.18, y, "No observed values", 6.8)
        else:
            _key(fig, x, y, PALETTE[j])
            _txt(fig, x + 0.18, y, LABEL[j], 6.8)
    levels = np.arange(len(ROWS), dtype=float)
    levels[4:] += 0.34
    levels[6:] += 0.34
    for i, (p, rows) in enumerate(results):
        panel_auc = any(rows[k]["auc"] is not None for k in ROWS)
        x0, y0 = 0.08 + (i % cols) * WIDTH / cols, top + (i // cols) * stride
        w = WIDTH / cols - 0.17
        _panel_title(fig, i, x0, y0, w - (0.46 if panel_auc else 0), p["title"])
        left = 0.57
        width = w - left - (0.51 if panel_auc else 0.1)
        ax = _axes(fig, x0 + left, y0 + 0.15, width, 2.04)
        _base(ax)
        ax.set(xlim=(0, 1), ylim=(levels[-1] + 0.60, -0.53))
        ax.set_xticks(np.linspace(0, 1, 5), labels=["0%", "25%", "50%", "75%", "100%"])
        ax.set_yticks(levels, labels=TICKS)
        if panel_auc:
            _txt(fig, x0 + w - 0.20, y0, "AUROC", 6.7, ha="center", weight="bold")
        for y, (key, mask) in zip(levels, _masks(p)):
            row = rows[key]
            if row["status"] != "estimated":
                ax.barh(y, 1, height=0.79, color="#F2F4F6")
                msg = "Zero total contribution" if row["status"] == "zero_total" else "Not reported"
                ax.text(0.5, y, msg, color=MUTED, fontsize=6.2, ha="center", va="center")
            else:
                x = 0.
                available = np.isfinite(p["x"][mask]).any(axis=0)
                for j in ORDER:
                    v = row["share_" + SEVEN[j]]
                    if v == 0:
                        continue
                    colour = PALETTE[j]
                    ax.barh(y, v, left=x, height=0.79, color=colour, linewidth=0,
                            edgecolor="#FFFFFFB0", hatch=None if available[j] else "////")
                    if v >= 0.10:
                        text = f"{100 * v:.0f}%" if width * v < 0.34 else f"{100 * v:.1f}%"
                        ax.text(x + v / 2, y, text, fontsize=5.65 if cols == 2 else 6.6,
                                color=_text_colour(colour), ha="center", va="center")
                    x += v
            if panel_auc:
                v = row["auc"]
                bg = AUC(np.clip((v - 0.5) * 2, 0, 1)) if v is not None else "#F2F4F6"
                ax.barh(y, 0.40 / width, left=1 + 0.11 / width, color=bg, height=0.79,
                        clip_on=False)
                ax.text(1 + 0.31 / width, y, "–" if v is None else f"{v:.3f}",
                        ha="center", va="center", color=_text_colour(bg), fontsize=6.4)
    _txt(fig, WIDTH / 2, end, "Share of mean absolute SHAP across the seven current response indicators",
         7.4, ha="center", weight="bold")
    _txt(fig, WIDTH / 2, end + 0.17,
         "Shares ≥10% are labelled. Age, sex and education strata overlap. Unavailable inputs can still contribute through missingness.",
         6.3, color=MUTED, ha="center")
    if has_auc:
        _txt(fig, 1.1, end + 0.37, "AUROC", 6.5, weight="bold")
        _txt(fig, 1.63, end + 0.37, "≤0.50", 6.3)
        _gradient(fig, 2.0, end + 0.37, 1., AUC)
        _txt(fig, 3.08, end + 0.37, "1.00", 6.3)
        _txt(fig, 3.55, end + 0.37, "A dash indicates an unavailable estimate.", 6.3, color=MUTED)
    return fig


def _save(fig, prefix, files):
    try:
        for fmt in ("pdf", "png"):
            with BytesIO() as buff:
                meta = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else {}
                fig.savefig(buff, format=fmt, dpi=DPI, facecolor="white", metadata=meta)
                files[f"{prefix}.{fmt}"] = buff.getvalue()
    finally:
        fig.clear()


def render(panels):
    """Return ({basename: bytes}, list[dict]). mean_abs_* and share_* use 0–1 units."""
    items = [_data(p) for p in panels]
    if not 1 <= len(items) <= 6 or len({p["title"] for p in items}) != len(items):
        raise ValueError("Expected one to six uniquely titled panels")
    results = [(p, _summary(p)) for p in items if not p["pooled"]]
    if not results:
        raise ValueError("Need at least one non-pooled panel")
    files = {}
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "hatch.linewidth": 0.42, "text.parse_math": False,
                         "savefig.bbox": None}):
        _save(_figure3(items), "Figure3", files)
        _save(_figure4(results), "Figure4", files)
    return files, [row for _, rows in results for row in rows.values()]
