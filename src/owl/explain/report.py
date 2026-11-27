# five-page pdf report for one slide
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from owl.explain.concepts import artefact_clusters, cluster_name, top_tiles

PAGE = (11, 8.5)

METHOD_NOTE = [
    ("How this report was made",
     "The slide was split into tiles of {tile_px} px at {mpp} um/px. A frozen pathology foundation model "
     "({encoder}) turned each tile into a feature vector. An **additive multiple-instance model** gives every tile "
     "a risk contribution, and these contributions **add up exactly** to the slide's risk, so the map shows exactly "
     "what the model used, **not an after-the-fact estimate**. Risk was turned into a recurrence-free curve with a Cox "
     "baseline (Breslow) fitted on training data; the chances of no recurrence at 5 and 10 years are read off "
     "that curve. **Several models trained on different data splits were averaged**; the ranges show the "
     "lowest and highest of their estimates."),
    ("Colour key",
     "**Red** regions push the prediction towards earlier recurrence, **blue** regions towards later recurrence. "
     "Colours are scaled within this slide and reach full strength at the 99th percentile of its tile "
     "contributions."),
    ("Tissue groups",
     "Tiles were clustered by appearance (32 fine-grained clusters of the image features; **appearance only, not "
     "risk**). Repeating the clustering with different random starts showed that only coarse groups are "
     "**reproducible**: the clusters were merged into groups by their similarity, and a group or cluster is named "
     "specifically only if it stayed together across repeats; one broad group is labelled as mixed. Names describe "
     "what tiles of a group **typically** look like (architecture and cells, no grading terms) and were drafted "
     "from example tiles and checked in a second, independent review; **an individual tile may differ**. Group "
     "names, not the cluster numbers shown in brackets, carry the description. Empty glass and out-of-focus tissue are **image artefacts** "
     "and are **left out of the prediction** (removing them did not change the model's accuracy in "
     "cross-validation)."),
    ("Limits",
     "Grading, stage and margin status were **not given to the model** and are not assessed. The model sees "
     "only the image, so it can still respond to visible features linked to them, such as **surgical ink** at "
     "the tissue edge. It was trained on prostatectomies from one centre (Radboud) plus TCGA-PRAD. "
     "Associations are **not causal**. This is a **research output, not a diagnostic report**."),
]


def _ordinal(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _model_range(extras, year):
    v = extras.get(f"fold_rfs{year}") or []
    if not v:
        return ""
    lo, hi = round(100 * min(v)), round(100 * max(v))
    return f" ({len(v)} models: {lo}%)" if lo == hi else f" ({len(v)} models: {lo}\u2013{hi}%)"


def _share_list(rows, total):
    return ", ".join(f"**{r[0]}** ({100 * abs(r[1]) / total:.0f}%" + (f"; {r[3]}" if len(r) > 3 and r[3] else "") + ")"
                     for r in rows)


def summary_text(years, risk_cls, percentile, n_tiles, concept_rows, rfs=None, tau=None, extras=None):
    level = {"low": "low", "medium": "intermediate", "high": "high"}.get(risk_cls, risk_cls)
    out = []
    first = f"This patient's predicted risk of biochemical recurrence is **{level}**."
    extras = extras or {}
    if rfs:
        first += (" The model estimates a " + " and a ".join(
            f"**{100 * p:.0f}%** chance of no recurrence at **{y} years**" + _model_range(extras, y)
            for y, p in sorted(rfs.items())) + ".")
    if percentile < 50:
        first += f" This is **lower risk than {100 - percentile:.0f}%** of patients in the training cohort."
    else:
        first += f" This is **higher risk than {percentile:.0f}%** of patients in the training cohort."
    out.append(("Overall", first))

    pos = [r for r in concept_rows if r[1] > 0]
    neg = [r for r in concept_rows if r[1] < 0]
    pos_total, neg_total = sum(r[1] for r in pos), -sum(r[1] for r in neg)
    up = [r for r in sorted(pos, key=lambda r: -r[1]) if r[1] / pos_total >= 0.02][:3] if pos_total else []
    down = [r for r in sorted(neg, key=lambda r: r[1]) if -r[1] / neg_total >= 0.02][:3] if neg_total else []
    up_q = down_q = ""
    if up and down:
        if neg_total >= 2 * pos_total:
            up_q = ", to a much smaller extent"
        elif pos_total >= 2 * neg_total:
            down_q = ", to a much smaller extent"
    order = [("down", down, neg_total), ("up", up, pos_total)]
    if pos_total > neg_total:
        order = order[::-1]
    for kind, rows, total in order:
        if not rows:
            continue
        word = "lowering" if kind == "down" else "raising"
        q = down_q if kind == "down" else up_q
        out.append((f"What {'lowered' if kind == 'down' else 'raised'} the risk{q}",
                    _share_list(rows, total) + f". Tissue patterns, named by their typical appearance; percentages "
                    f"are each pattern's share of all the risk-{word} contributions."))
    if not concept_rows:
        out.append(("Tissue patterns", "No breakdown by tissue pattern is available for this model."))
    if rfs and ("rfs5_without_up" in extras or "rfs5_without_down" in extras):
        parts = []
        if "rfs5_without_up" in extras:
            parts.append(f"without the 5% of tissue that **raises** the risk most, the estimated chance of no "
                         f"recurrence at 5 years would be **{100 * extras['rfs5_without_up']:.0f}%**")
        if "rfs5_without_down" in extras:
            parts.append(f"without the 5% that **lowers** it most, it would be **{100 * extras['rfs5_without_down']:.0f}%**")
        def reading(key, word):
            if key not in extras:
                return None
            shift = abs(extras[key] - rfs[5]) * 100
            return (f"the risk-{word} effect is **concentrated in a few regions**" if shift >= 5 else
                    f"the risk-{word} effect is **spread over much of the tissue**")
        notes = [r for r in (reading("rfs5_without_up", "raising"), reading("rfs5_without_down", "lowering")) if r]
        if len(notes) == 2 and notes[0].split("effect is ")[1] == notes[1].split("effect is ")[1]:
            notes = ["both the risk-raising and the risk-lowering effects are " + notes[0].split("effect is ")[1]]
        out.append(("How much it rests on a few areas", f"Now **{100 * rfs[5]:.0f}%**; " + "; ".join(parts)
                    + ". So " + " and ".join(notes) + " (a change of 5 points or more counts as concentrated)."))
    if extras.get("fold_classes"):
        fc = extras["fold_classes"]
        agree = sum(c == risk_cls for c in fc)
        out.append(("Agreement between models",
                    f"{len(fc)} models were trained on different data splits of the training patients, "
                    f"and **{agree} of them** placed this patient in the **{risk_cls}** risk group."))
    q = extras.get("quality")
    if q:
        out.append(("Image quality", "; ".join(f"{lab} (**{100 * v:.1f}%** of tiles)" for lab, v in q)
                    + ". Large values mean the image itself limits the reliability of the prediction."))
    n_scored, n_art = extras.get("n_scored", n_tiles), extras.get("n_artefact", 0)
    cov = extras.get("named_share")
    out.append(("Tiles analysed", f"The model scored **{n_scored:,}** tissue tiles"
                + (f"; **{n_art:,}** tile{'s' if n_art != 1 else ''} of empty glass or out-of-focus tissue "
                   f"{'were' if n_art != 1 else 'was'} left out of the prediction."
                   if n_art else ".")
                + (f" Specifically named tissue groups cover **{100 * cov:.0f}%** of the scored tiles; the rest is in the "
                   "broad **mixed** group, which was not reproducible enough to describe more specifically."
                   if cov is not None else "")))
    return out


_WIDTHS = {}
H1, H2, BODY, CAPTION = 14, 11, 9.5, 9
BORDERLINE, CORE = 0.05, 0.15
MIN_SHOWN = 0.10
MIN_ABS = 0.0005


def _heading(fig, text):
    fig.text(0.04, 0.955, text, fontsize=H1, weight="bold", va="top")


def _subheading(fig, x, y, text):
    fig.text(x, y, text, fontsize=H2, weight="bold", va="top")


def _tokens(text):
    out, bold, prev_end_space = [], False, True
    for part in text.split("**"):
        words = part.split()
        for j, w in enumerate(words):
            glued = j == 0 and out and not prev_end_space and not part[:1].isspace()
            out.append((w, bold, bool(glued)))
        if part:
            prev_end_space = part[-1].isspace()
        bold = not bold
    return out


def _word_w(fig, word, bold, fs, family):
    key = (word, bold, fs, family)
    if key not in _WIDTHS:
        t = fig.text(0, 0, word, fontsize=fs, weight="bold" if bold else "normal", family=family)
        _WIDTHS[key] = t.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
        t.remove()
    return _WIDTHS[key]


def _layout(fig, text, width, fs, family="sans-serif"):
    space = _word_w(fig, "a a", False, fs, family) - _word_w(fig, "aa", False, fs, family)
    lines, line, x = [], [], 0.0
    for word, bold, glued in _tokens(text):
        w = _word_w(fig, word, bold, fs, family)
        if glued and line:
            x -= space
        if line and x + w > width and not glued:
            lines.append(line)
            line, x = [], 0.0
        line.append((word, bold, x))
        x += w + space
    if line:
        lines.append(line)
    return lines


def _draw_lines(fig, x, y, lines, fs, line_h, family="sans-serif"):
    for i, line in enumerate(lines):
        for word, bold, off in line:
            fig.text(x + off, y - i * line_h - 0.78 * line_h, word, fontsize=fs,
                     weight="bold" if bold else "normal", family=family, va="baseline")


def rich_text(fig, x, y, text, width, fs=9, family="sans-serif"):
    line_h = 0.0205 * fs / 9
    lines = _layout(fig, text, width, fs, family)
    _draw_lines(fig, x, y, lines, fs, line_h, family)
    return line_h * len(lines)


def _sentences(text):
    return [t for t in re.split(r"(?<=\.)\s+(?=[A-Z(*])", text.strip()) if t]


def _fit_bullets(fig, groups, width, height, sizes, gap=0.35):
    for fs in sizes:
        line_h = 0.0205 * fs / 9
        laid, need = [], 0.0
        for heading, items in groups:
            rows = [_layout(fig, it, width - 0.02, fs) for it in items]
            need += (1.6 * line_h if heading else 0) + sum(line_h * len(r) + gap * line_h for r in rows) + 0.5 * line_h
            laid.append((heading, rows))
        if need <= height:
            break
    return fs, line_h, laid


def _draw_bullets(fig, x, y, groups, width, bottom=0.04, sizes=(BODY, 9, 8.5, 8, 7.5, 7, 6.5), gap=0.35):
    fs, line_h, laid = _fit_bullets(fig, groups, width, y - bottom, sizes, gap)
    for heading, rows in laid:
        if heading:
            _subheading(fig, x, y, heading)
            y -= 1.6 * line_h
        for lines in rows:
            fig.text(x + 0.004, y - 0.78 * line_h, "\u2022", fontsize=fs, va="baseline")
            _draw_lines(fig, x + 0.02, y, lines, fs, line_h)
            y -= line_h * len(lines) + gap * line_h
        y -= 0.5 * line_h
    return y


def _text_page(pdf, title, paras, width=0.90):
    fig = plt.figure(figsize=PAGE)
    _heading(fig, title)
    for fs in (BODY, 9, 8.5, 8, 7.5, 7):
        line_h = 0.0205 * fs / 9
        blocks = [(h, _layout(fig, t, width, fs)) for h, t in paras]
        if sum(1.6 * line_h + line_h * len(b) + 0.9 * line_h for h, b in blocks) <= 0.84:
            break
    y = 0.88
    for heading, lines in blocks:
        _subheading(fig, 0.04, y, heading)
        y -= 1.6 * line_h
        _draw_lines(fig, 0.04, y, lines, fs, line_h)
        y -= line_h * len(lines) + 0.9 * line_h
    pdf.savefig(fig)
    plt.close(fig)


def build_report(path, *, wsi, thumb, grid, scores, coords, section_ids, attrs, years,
                 risk_cls, percentile, curve, encoder_name, tau, concept=None, k=8, centred=False, extras=None):
    vals = np.abs(grid[np.isfinite(grid) & (grid != 0)])
    lim = float(np.percentile(vals, 99)) if vals.size else 1.0
    lim = lim or 1.0
    names = concept["names"] if concept else {}
    artefacts = artefact_clusters(names)
    assign = concept["assign"] if concept else None
    up, down = top_tiles(scores, k, clusters=assign, exclude=artefacts, min_frac=MIN_SHOWN, floor_abs=MIN_ABS)
    purity = concept.get("purity") if concept else None
    second = concept.get("second") if concept else None

    percentiles = ((concept or {}).get("typicality") or {}).get("percentiles", {})

    def tile_codes(i):
        c = [int(assign[i])]
        if purity is not None and purity[i] < BORDERLINE:
            c.append(int(second[i]))
        return c

    def pct(i):
        q = percentiles.get(str(int(assign[i])))
        return None if not q else int(min(99, np.searchsorted(q, purity[i])))

    def tile_label(i):
        if fam_of:
            return textwrap.fill(fam_of.get(int(assign[i]), (f"pattern C{assign[i]}",))[0], 24) + f"\n(C{assign[i]})"
        if purity is None:
            return f"C{assign[i]}"
        if purity[i] < BORDERLINE:
            kinds = {fam_of.get(int(assign[i]), ("", "", ""))[2], fam_of.get(int(second[i]), ("", "", ""))[2]}
            kind = "mixed tissue" if kinds == {"gland", "stroma"} else "borderline"
            return f"C{assign[i]}/C{second[i]} {kind}"
        level = "core" if purity[i] >= CORE else "typical"
        n = pct(i)
        return f"C{assign[i]} {level}" + (f" ({n}{_ordinal(n)} pct)" if n is not None else "")


    families = (concept or {}).get("families") or {}
    fam_of = {int(c): (name, v.get("colour", "#999999"), v.get("kind", "")) for name, v in families.items()
              for c in v.get("clusters", [])}
    concept_rows, chart_rows = [], []
    if concept and fam_of:
        contrib = np.asarray(concept["contrib"])
        for name, v in families.items():
            if v.get("kind") == "artefact":
                continue
            members = [int(c) for c in v.get("clusters", [])]
            c = float(contrib[members].sum())
            if c == 0:
                continue
            note = ""
            pc = (extras or {}).get("pattern_consistency", {}).get(str(members[0])) if len(members) == 1 else None
            if pc and pc.get("n_slides", 0) >= 20 and pc.get("share_raises") is not None:
                sr = pc["share_raises"]
                note = (f"raises the risk in {100 * sr:.0f}% of training slides" if sr >= 0.5
                        else f"lowers the risk in {100 * (1 - sr):.0f}% of training slides")
            chart_rows.append((name, c))
            concept_rows.append((name, c, True, note))
    elif concept:
        known = {int(i) for i, v in names.items() if v.get("known")}
        for i, c in enumerate(concept["contrib"]):
            if c == 0:
                continue
            chart_rows.append((f"C{i} " + cluster_name(names, i).replace(f"pattern C{i}", "").strip()
                               + (" (artefact)" if i in artefacts else ""), float(c)))
            if i not in artefacts:
                pc = (extras or {}).get("pattern_consistency", {}).get(str(i))
                note = ""
                if pc and pc.get("n_slides", 0) >= 20 and pc.get("share_raises") is not None:
                    sr = pc["share_raises"]
                    note = (f"raises the risk in {100 * sr:.0f}% of training slides" if sr >= 0.5
                            else f"lowers the risk in {100 * (1 - sr):.0f}% of training slides")
                concept_rows.append((cluster_name(names, i), float(c), i in known, note))
    rfs = curve["rfs"]
    extras = dict(extras or {})
    if fam_of and assign is not None and len(assign):
        scored = np.array([fam_of.get(int(c), ("", "", ""))[2] != "artefact" for c in assign])
        named = np.array([fam_of.get(int(c), ("", "", ""))[2] != "artefact" and "(mixed)" not in
                          fam_of.get(int(c), ("",))[0] for c in assign])
        if scored.any():
            extras["named_share"] = float(named.sum() / scored.sum())
    if assign is not None and len(assign):
        q = []
        for c in sorted(artefacts):
            q.append((cluster_name(names, c), float(np.mean(assign == c))))
        for c, v in names.items():
            if v.get("ink") and int(c) not in artefacts:
                q.append((v["name"], float(np.mean(assign == int(c)))))
        extras["quality"] = q

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=PAGE)
        _heading(fig, "Biochemical recurrence after prostatectomy: interpretability report")
        rich_text(fig, 0.04, 0.915, "**Contents:**  1 prediction and attribution map  |  2 tiles that raise and lower the risk most  |  "
                  "3 risk by tissue group  |  4 summary  |  5 method and limits",
                  0.94, fs=CAPTION)
        ax = fig.add_axes([0.03, 0.07, 0.6, 0.78])
        ax.imshow(thumb)
        scale = attrs["wsi_dimensions"][0] / thumb.shape[1]
        t = attrs["tile_size_level0"] / scale
        ax.imshow(np.ma.masked_invalid(grid), cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.75,
                  extent=(0, grid.shape[1] * t, grid.shape[0] * t, 0), interpolation="nearest")
        ax.set_xlim(0, thumb.shape[1]), ax.set_ylim(thumb.shape[0], 0)
        ax.axis("off")
        rich_text(fig, 0.03, 0.045, "**Figure 1. Attribution map:** **red** regions raise the risk above a typical "
                  "training patient's, **blue** regions lower it.", 0.62, fs=CAPTION)
        ax2 = fig.add_axes([0.69, 0.42, 0.28, 0.36])
        ct = curve["t"]
        ax2.fill_between(ct, 100 * curve["cohort"][0], 100 * curve["cohort"][2], color="lightgray",
                         label="training cohort, 10th-90th percentile")
        ax2.plot(ct, 100 * curve["cohort"][1], color="gray", lw=1, ls="--", label="training cohort, median")
        ax2.plot(ct, 100 * curve["slide"], color="crimson", lw=2, label="this slide")
        for y in (5, 10):
            ax2.plot(y, 100 * rfs[y], "o", color="crimson", ms=4)
        ax2.set(xlim=(0, ct[-1]), ylim=(0, 101), xlabel="years after surgery",
                ylabel="% without recurrence")
        rich_text(fig, 0.69, 0.335, "**Figure 2.** Predicted recurrence-free curve for **this patient** (red) against "
                  "the training cohort (grey).", 0.29, fs=CAPTION)
        ax2.legend(fontsize=7, loc="lower left")
        fc = extras.get("fold_classes") or []
        _subheading(fig, 0.69, 0.25, f"Risk group: {risk_cls}")
        pts = ["Risk groups are **thirds of the training patients** (low = longest predicted recurrence-free time)"]
        if fc:
            pts.append(f"**{len(fc)} models** trained on different data splits: **{sum(c == risk_cls for c in fc)} of "
                       f"{len(fc)}** placed this patient in the **{risk_cls}** risk group")
        pts += [f"No recurrence at 5 years: **{100 * rfs[5]:.0f}%**" + _model_range(extras, 5),
                f"No recurrence at 10 years: **{100 * rfs[10]:.0f}%**" + _model_range(extras, 10),
                (f"**Lower risk than {100 - percentile:.0f}%** of the training cohort" if percentile < 50
                 else f"**Higher risk than {percentile:.0f}%** of the training cohort")]
        _draw_bullets(fig, 0.69, 0.21, [(None, pts)], 0.29, bottom=0.02)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, k, figsize=PAGE)
        fig.subplots_adjust(left=0.04, right=0.96, top=0.83, bottom=0.42 if fam_of else 0.45, wspace=0.12,
                            hspace=1.25 if fam_of else 0.95)
        for row, (title, idx) in enumerate((("Raising the risk most (red on the attribution map, Figure 1)", up),
                                            ("Lowering the risk most (blue on the attribution map, Figure 1)", down))):
            for ax in axes[row]:
                ax.axis("off")
            _subheading(fig, 0.04, axes[row][0].get_position().y1 + 0.045, title)
            if not len(idx):
                pos = axes[row][0].get_position()
                rich_text(fig, 0.04, pos.y0 + 0.6 * pos.height,
                          "No single tile moves the risk noticeably in this direction (each contributes less than "
                          "0.0005). Any effect in this direction is spread thinly over many tiles; the totals per "
                          "group are on page 3.", 0.90, fs=CAPTION)
            for ax, i in zip(axes[row], idx):
                ax.imshow(wsi.read_tile(tuple(coords[i]), attrs["target_mpp"], attrs["tile_size"]))
                ax.text(0.5, -0.06, f"{scores[i]:+.3f}" + (f"\n{tile_label(i)}" if assign is not None else ""),
                        transform=ax.transAxes, ha="center", va="top", fontsize=7.5 if fam_of else 8, linespacing=1.25)
        _heading(fig, "Tiles that raise and lower the risk most")
        side = attrs["tile_size"] * attrs["target_mpp"]
        total = ("how far this slide's risk lies from a typical training patient's is the sum over all tiles"
                 if centred else "the slide risk is the sum over all tiles")
        if assign is not None and not fam_of:
            shown = list(dict.fromkeys(c for i in list(up) + list(down) for c in tile_codes(i)))
            items = [f"**C{c}:** {cluster_name(names, c)}" for c in shown]
            half = (len(items) + 1) // 2
            _subheading(fig, 0.04, 0.40, "Tissue patterns shown")
            fs_leg = _fit_bullets(fig, [(None, items[:half])], 0.45, 0.37 - 0.185, (CAPTION, 8.5, 8, 7.5, 7), 0.05)[0]
            for col, chunk in enumerate((items[:half], items[half:])):
                _draw_bullets(fig, 0.04 + col * 0.47, 0.37, [(None, chunk)], 0.45, bottom=0.185,
                              sizes=(fs_leg,), gap=0.05)
        cap_y = 0.30 if fam_of else 0.165
        rich_text(fig, 0.04, cap_y, f"**Figure 3.** Each picture is **one tile** ({side:.0f} um across).", 0.92,
                  fs=CAPTION)
        _draw_bullets(fig, 0.04, cap_y - 0.035, [(None, [
            f"The number under it is the tile's **contribution to the slide risk** (log hazard; {total}); the label "
            "is the **tissue group** the tile belongs to, with its fine-grained cluster number in brackets.",
            "Group names describe what tiles of that group **typically** look like, **not necessarily this exact "
            "tile**. Only groups that proved **reproducible** when the clustering was repeated are named "
            "specifically (see Method)." if fam_of else
            "Pattern names describe what tiles of that pattern **typically** look like, **not necessarily this exact "
            "tile**. **core** / **typical**: the tile clearly / less clearly belongs to its pattern, with its rank "
            "among the training tiles of that pattern (pct); **borderline**: about halfway between two patterns, both "
            "shown; **mixed tissue**: halfway between a gland and a stroma pattern (likely both in one tile).",
            "**At most two tiles per fine-grained cluster** are shown, and only tiles reaching 10% of the strongest "
            "tile in the same direction; **empty glass and out-of-focus tissue are left out**. Totals per group "
            "are on page 3."])], 0.92, bottom=0.01, sizes=(CAPTION, 8.5, 8, 7.5), gap=0.15)
        pdf.savefig(fig)
        plt.close(fig)

        summ = summary_text(years, risk_cls, percentile, len(scores), concept_rows, rfs=rfs, tau=tau, extras=extras)
        pattern_rows = [r for r in summ if r[0].startswith(("What lowered", "What raised", "Tissue patterns"))]
        other_rows = [r for r in summ if r not in pattern_rows]
        fig = plt.figure(figsize=PAGE)
        _heading(fig, "Risk by tissue group")
        ax = fig.add_axes([0.40, 0.60, 0.54, 0.30])
        if chart_rows:
            rows = sorted(chart_rows, key=lambda r: -abs(r[1]))[:10][::-1]
            ax.barh([textwrap.shorten(r[0], 60, placeholder="...") for r in rows], [r[1] for r in rows],
                    color=["crimson" if r[1] > 0 else "steelblue" for r in rows], height=0.6)
            ax.axvline(0, color="black", lw=0.5)
            ax.tick_params(axis="both", labelsize=8)
            ax.set_xlabel("summed contribution to risk (log hazard)", fontsize=8.5)
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "No breakdown by tissue pattern is available", ha="center")
        rich_text(fig, 0.04, 0.545, "**Figure 4. Risk by tissue group:** summed contribution of each group's tiles; "
                  "**red raises** the risk, **blue lowers** it.", 0.92, fs=CAPTION)
        bullets_x, bullets_w = 0.04, 0.90
        if fam_of and assign is not None:
            from matplotlib.colors import to_rgba
            t0 = attrs["tile_size_level0"]
            W, H = attrs["wsi_dimensions"]
            img = np.zeros((int(np.ceil(H / t0)), int(np.ceil(W / t0)), 4))
            for (x0, y0), c in zip(coords, assign):
                img[int(y0 // t0), int(x0 // t0)] = to_rgba(fam_of.get(int(c), ("", "#999999", ""))[1], 0.85)
            axm = fig.add_axes([0.03, 0.09, 0.30, 0.40])
            axm.imshow(thumb)
            scale = W / thumb.shape[1]
            axm.imshow(img, extent=(0, img.shape[1] * t0 / scale, img.shape[0] * t0 / scale, 0),
                       interpolation="nearest")
            axm.set_xlim(0, thumb.shape[1]), axm.set_ylim(thumb.shape[0], 0)
            axm.axis("off")
            present = list(dict.fromkeys(fam_of[int(c)][0] for c in assign if int(c) in fam_of))
            yy = 0.47
            for name, v in families.items():
                if name not in present:
                    continue
                fig.patches.append(plt.Rectangle((0.345, yy - 0.012), 0.012, 0.012, color=v.get("colour", "#999999"),
                                                 transform=fig.transFigure, figure=fig))
                lab = textwrap.fill(name, 30)
                fig.text(0.362, yy, lab, fontsize=7, va="top")
                yy -= 0.021 + 0.015 * lab.count("\n")
            rich_text(fig, 0.03, 0.075, "**Figure 5. Tissue groups on the slide.**", 0.45,
                      fs=CAPTION)
            bullets_x, bullets_w = 0.585, 0.39
        groups = []
        for lab, txt in pattern_rows:
            listed, _, note = txt.partition(". ")
            groups.append((lab, [it.strip() + (")" if not it.strip().endswith(")") else "")
                                 for it in listed.split("), ") if it.strip()]))
        if pattern_rows:
            groups.append((None, ["Tissue groups are **named by their typical appearance**; each percentage is the "
                                  "group's share of all the risk-lowering (or risk-raising) contributions."]))
        _draw_bullets(fig, bullets_x, 0.49, groups, bullets_w, gap=0.3)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=PAGE)
        _heading(fig, "Summary")
        _draw_bullets(fig, 0.04, 0.88, [(None, [f"**{lab}:** {txt}" for lab, txt in other_rows])], 0.90,
                      gap=0.6)
        pdf.savefig(fig)
        plt.close(fig)

        paras = [(h, b.format(tile_px=attrs["tile_size"], mpp=attrs["target_mpp"], encoder=encoder_name, tau=tau))
                 for h, b in METHOD_NOTE]
        if centred:
            paras[0] = (paras[0][0], paras[0][1].replace(
                "**add up exactly** to the slide's risk",
                "**add up exactly** to the difference between this slide's risk and that of a typical training patient"))
            paras[1] = (paras[1][0], "Each tile's contribution is measured from the risk of a **typical patient** in "
                        "the training cohort (the median), so **red** regions push this slide's risk **above** a typical "
                        "patient's and **blue** regions **below** it; the contributions add up to that difference. "
                        + paras[1][1].split(". ", 1)[1])
        if attrs.get("n_tiles_encoded", 0) < attrs.get("n_tiles_total", 0):
            paras.append(("Time limit",
                          f"This slide has {attrs['n_tiles_total']:,} tissue tiles, more than fit in the time "
                          f"allowed per case, so {attrs['n_tiles_encoded']:,} tiles spread evenly over all tissue "
                          "were analysed. On the map, the remaining tiles show the value of the nearest analysed "
                          "tile."))
        cv = extras.get("cv")
        if cv:
            paras.insert(3, ("How far to trust the ranking",
                             f"In cross-validation on {cv['n']} training patients ({cv['n_events']} recurrences), the "
                             f"model put **{100 * cv['c_index']:.0f}%** of comparable patient pairs in the right order "
                             f"(C-index **{cv['c_index']:.2f}**, 95% CI {cv['ci_low']:.2f}-{cv['ci_high']:.2f}; 0.50 = chance). "
                             "It was not given grade, stage or margin status."))
        paras.append(("Submitted challenge score",
                      f"The time-to-recurrence value submitted to the challenge for this case is **{years:.1f}**: the "
                      f"restricted mean recurrence-free time up to {tau:.1f} years (the area under this patient's "
                      "recurrence-free curve). It is used only to **rank patients against each other** and is **not "
                      "a prediction of when recurrence will occur**: it is long because most patients never recur. "
                      "The risk group is derived from it: the shortest third of the training patients' predicted times "
                      "is high risk, the middle third medium and the longest third low."))
        ver = [f"encoder {encoder_name}", f"tiles of {attrs['tile_size']} px at {attrs['target_mpp']} um/px"]
        if extras.get("run"):
            ver.append(f"trained model {extras['run']} (5-fold, RUMC + TCGA-PRAD)")
        if extras.get("packaged"):
            ver.append(f"packaged {extras['packaged']}")
        if extras.get("groups_file"):
            ver.append(f"tissue groups from {extras['groups_file']}")
        if extras.get("names_file"):
            ver.append(f"cluster flags from {extras['names_file']}")
        paras.append(("Version", "; ".join(ver).replace(". ", ", ") + "."))
        _text_page(pdf, "Method and limits", paras)
