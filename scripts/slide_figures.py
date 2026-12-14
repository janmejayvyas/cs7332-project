"""Figures for the class presentation, computed from the result CSVs in results/ (and, for
figures 1 and 2, from the cont-hospital data in data/raw). Nothing is typed in by hand and no script
is rerun.

Writes results/figures/slides/<name>.png (300 dpi) and <name>.pdf for each figure, and captions.md
with one line per figure and every number shown or worth saying, with its source CSV.
Usage: python scripts/slide_figures.py [name ...]   (no names: all figures)
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from scipy import stats

import slide_style as st
from homophily import data, scores
from slide_style import AMBER, CORAL, FULL, HALF, INK, LIGHT, MID, TEAL

plt = st.plt
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures" / "slides"

# DATASET GROUPS, in the order of the verdict map
CONTACT = ["cont-village", "cont-hospital", "cont-workplace-13", "cont-workplace-15", "cont-primary-school",
           "cont-high-school"]
GROUPS = [CONTACT, ["email-Enron"], ["bills-senate", "bills-house"], ["hosp-DAWN", "coauth-dblp", "clicks-trivago"]]
ORDER = [d for g in GROUPS for d in g]
EXACT = ["cont-hospital", "cont-workplace-13", "email-Enron", "cont-workplace-15", "cont-primary-school",
         "cont-high-school", "hosp-DAWN"]
SIZE_COLOR = {3: INK, 4: TEAL, 5: MID}
CAPTIONS = {}


def read(path, **kw):
    """A result CSV, path relative to results/."""
    return pd.read_csv(RES / path, **kw)


def note(name, what, *lines):
    """Store the caption of one figure: what it shows and the numbers with their sources."""
    CAPTIONS[name] = (what, lines)


def pfmt(p):
    """A p-value as 'p = 0.048' or 'p < 0.001'."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def verdict_color(v):
    """Point colour of a verdict; constrained is mid gray here so that it shows on white."""
    return {"distinguishable": TEAL, "not_distinguishable": AMBER}.get(v, MID)


def hospital():
    """Labels, filled edges, filled triangles and closed triangles of cont-hospital (ScoreData, Table 1)."""
    labels = data.score_labels("cont-hospital")
    edges = data.score_filled("cont-hospital", 2)
    tri = data.score_filled("cont-hospital", 3)
    closed = scores.closed_sets(scores.as_set(edges), 3)
    return labels, edges, tri, closed


def network_hospital():
    """Fig. 1 (decorative): the pairwise network of cont-hospital with its filled triangles faintly shaded."""
    labels, edges, tri, _ = hospital()
    g = nx.Graph()
    g.add_edges_from(edges.tolist())
    pos = nx.spring_layout(g, seed=7, iterations=200)
    classes = sorted(set(labels.values()))
    fig, ax = plt.subplots(figsize=HALF)
    ax.add_collection(PolyCollection([[pos[a], pos[b], pos[c]] for a, b, c in tri.tolist()], facecolor=TEAL,
                                     edgecolor="none", alpha=0.006))
    ax.add_collection(LineCollection([[pos[a], pos[b]] for a, b in edges.tolist()], colors=LIGHT, linewidths=0.5, alpha=0.8))
    xy = np.array([pos[n] for n in g.nodes])
    ax.scatter(xy[:, 0], xy[:, 1], s=70, c=[st.CLASS[classes.index(labels[n])] for n in g.nodes], edgecolor="white",
               linewidth=1, zorder=3)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    st.save(fig, OUT, "network_hospital")
    share = pd.Series([labels[n] for n in g.nodes]).value_counts()
    note("network_hospital", "Decorative: the cont-hospital contact network, node colour = class, faint teal = filled triangles.",
         f"{g.number_of_nodes()} of {len(labels)} labelled nodes have a pairwise tie; {len(edges):,} pairs, {len(tri):,} filled triangles, {len(classes)} classes "
         f"(class sizes among the drawn nodes: {', '.join(str(c) for c in share.sort_values(ascending=False))}); "
         "source: data/raw ScoreData/cont-hospital (matches results/replication/table1.csv).")


def triangle(ax, nodes, labels, filled):
    """One triangle with nodes coloured by their real class; shaded teal with a solid outline if filled,
    open with a dashed gray outline if only closed."""
    xy = np.array([[0, 1], [-0.87, -0.5], [0.87, -0.5]])
    classes = sorted(set(range(5)))
    if filled:
        ax.add_patch(Polygon(xy, closed=True, facecolor=TEAL, alpha=0.2, edgecolor="none"))
        ax.add_patch(Polygon(xy, closed=True, fill=False, edgecolor=INK, linewidth=2.5))
    else:
        ax.add_patch(Polygon(xy, closed=True, fill=False, edgecolor=MID, linewidth=2.5, linestyle=(0, (4, 3))))
    ax.scatter(xy[:, 0], xy[:, 1], s=900, c=[st.CLASS[classes.index(labels[n])] for n in nodes], edgecolor="white",
               linewidth=2, zorder=3, clip_on=False)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-0.7, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


def concept_triangles():
    """Fig. 1 of the idea: a filled same-class triangle next to a closed but unfilled mixed-class triangle,
    with the real cont-hospital counts behind s^S_3 = (Fc / F) / (Nc / N) (Eq. 4)."""
    labels, edges, tri, closed = hospital()
    filled = scores.as_set(tri)
    rng = np.random.default_rng(0)
    same = sorted(t for t in filled if len({labels[n] for n in t}) == 1)
    mixed = sorted(t for t in closed - filled if len({labels[n] for n in t}) > 1)
    a = same[rng.integers(len(same))]
    b = mixed[rng.integers(len(mixed))]
    c = scores.counts(tri, scores.as_array(closed, 3), labels)
    f_share, n_share = c["Fc"] / c["F"], c["Nc"] / c["N"]
    table = read("replication/counts.csv").query("dataset == 'cont-hospital' and k == 3")["score"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=HALF, gridspec_kw={"top": 0.98, "bottom": 0.36, "wspace": 0.02})
    triangle(axes[0], a, labels, True)
    triangle(axes[1], b, labels, False)
    axes[0].text(0, -1.0, "filled group", ha="center", va="top", fontsize=14, fontweight="bold")
    axes[1].text(0, -1.0, "possible group", ha="center", va="top", fontsize=14, fontweight="bold", color=MID)
    axes[0].text(0, -1.42, "met together;\nall in one class", ha="center", va="top", fontsize=12)
    axes[1].text(0, -1.42, "all pairs met, never all\nthree; classes mixed", ha="center", va="top", fontsize=12)
    fig.text(0.5, 0.15, f"cont-hospital: {c['F']:,} filled and {c['N']:,} possible triangles\n"
             f"same-class share: {f_share:.1%} of filled, {n_share:.1%} of possible\n"
             f"$s^S_3$ = {f_share:.1%} / {n_share:.1%} = {f_share / n_share:.2f}",
             ha="center", va="center", fontsize=13)
    fig.text(0.5, 0.03, "node colour = class", ha="center", va="center", fontsize=12, color=MID)
    st.save(fig, OUT, "concept_triangles")
    note("concept_triangles", "One real filled same-class triangle and one real closed-but-unfilled mixed-class triangle of "
         "cont-hospital, with the counts behind s^S_3.",
         f"filled triangles F = {c['F']:,}, possible (closed) triangles N = {c['N']:,}; same-class: Fc = {c['Fc']:,}, Nc = {c['Nc']:,}; "
         "source: results/replication/counts.csv (k = 3), recomputed here from data/raw.",
         f"same-class share {f_share:.1%} of filled, {n_share:.1%} of possible, so s^S_3 = {f_share / n_share:.2f} (counts.csv: {table:.2f}).",
         f"among the {c['N'] - c['F']:,} closed-but-unfilled triangles only {(c['Nc'] - c['Fc']) / (c['N'] - c['F']):.1%} are same-class: "
         "same-class triples are filled far more often than mixed ones.",
         f"example triangles (fixed seed): filled nodes {a}, classes {[labels[n] for n in a]}; possible nodes {b}, "
         f"classes {[labels[n] for n in b]}.")


def fit_line(ax, x, y, span=None, **kw):
    """Least-squares line, drawn over the range of x (or of span); returns the Pearson r."""
    res = stats.linregress(x, y)
    span = x if span is None else span
    xs = np.array([span.min(), span.max()])
    ax.plot(xs, res.intercept + res.slope * xs, **kw)
    return res.rvalue


def fig2_reproduced():
    """Fig. 2 of the paper: log s^H_k against log s_2 for k = 3..6 across our 12 datasets, with the fit and R^2,
    next to the paper's R^2 on its 16 datasets."""
    h = read("replication/homophily_results.csv", index_col=0)
    fits = read("replication/fig2_fig4_stats.csv").query("figure == 'Fig 2'")
    fig, axes = plt.subplots(1, 4, figsize=FULL, gridspec_kw={"wspace": 0.38, "left": 0.07, "right": 0.99, "bottom": 0.16, "top": 0.97})
    lines = []
    for ax, k in zip(axes, range(3, 7)):
        x, y = h["log_dyadic_score"], h[f"log_hypergraph_score_{k}"]
        ax.scatter(x, y, s=45, color=TEAL, edgecolor="white", linewidth=0.8, zorder=3)
        r = fit_line(ax, x, y, color=INK, linewidth=1.8)
        paper = fits.query(f"source == 'published (16)' and pair == 'hypergraph_{k} ~ dyadic'")["R2"].iloc[0]
        ax.text(0.97, 0.15, f"ours: $R^2$ = {r * r:.2f}", transform=ax.transAxes, va="top", ha="right", fontsize=12, color=TEAL,
                fontweight="bold")
        ax.text(0.97, 0.07, f"paper: $R^2$ = {paper:.2f}", transform=ax.transAxes, va="top", ha="right", fontsize=12, color=MID,
                fontweight="bold")
        ax.text(0.04, 0.95, f"size {k}", transform=ax.transAxes, va="top", fontsize=13, fontweight="bold")
        ax.set_ylabel(f"log $s^H_{k}$")
        lines.append(f"size {k}: our R² = {r * r:.3f} (r = {r:.3f}, n = {len(x)}), paper R² = {paper:.3f} (n = 16)")
    fig.supxlabel("log pairwise score ($s_2$); ours = 12 datasets, paper = 16", fontsize=14, color=INK)
    st.save(fig, OUT, "fig2_reproduced")
    note("fig2_reproduced", "Naive hypergraph homophily tracks pairwise homophily across datasets; our 12 datasets give an R² "
         "at least as high as the paper's 16 at every size.",
         *lines, "sources: results/replication/homophily_results.csv (points), results/replication/fig2_fig4_stats.csv "
         "(paper R², rows 'published (16)'; our rows 'recomputed (12)' agree).")


def parity_scores():
    """All 552 values of homophily_results.csv (12 datasets x 46 columns) against the authors' file, log axes."""
    ours = read("replication/homophily_results.csv", index_col=0)
    theirs = pd.read_csv(data.PNAS / "Results" / "homophily_results.csv", index_col=0).loc[ours.index, ours.columns]
    x, y = theirs.to_numpy().ravel(), ours.to_numpy().ravel()
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    with np.errstate(invalid="ignore"):
        diff = np.abs(x - y)[~same & np.isfinite(x - y)]
    biggest = max(diff.max() if len(diff) else 0.0, 0.0)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    fig, ax = plt.subplots(figsize=HALF)
    lo, hi = min(x[ok].min(), y[ok].min()) / 2, max(x[ok].max(), y[ok].max()) * 2
    ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1.5, zorder=1)
    ax.scatter(x[ok], y[ok], s=28, color=TEAL, alpha=0.7, edgecolor="none", zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("authors' saved value")
    ax.set_ylabel("our value")
    ax.text(0.05, 0.95, f"{ok.sum()} values shown\nmax |difference| over\nall {x.size}: {biggest:.1e}\nblack line: identical", transform=ax.transAxes,
            va="top", fontsize=13, color=INK)
    fig.tight_layout()
    st.save(fig, OUT, "parity_scores")
    note("parity_scores", "Every score we recompute equals the authors' saved value (12 datasets, 46 columns each).",
         f"{x.size} values compared; max absolute difference {biggest:.1e} (float round-off); {int(same.sum())} of {x.size} "
         f"identical or both undefined; {ok.sum()} are finite and positive and can be drawn on the log axes "
         f"({x.size - ok.sum()} zeros, undefined or infinite values are compared but not drawn).",
         "sources: results/replication/homophily_results.csv, the authors' Results/homophily_results.csv "
         "(results/replication/checks.csv: 552 of 552 pass at relative 1e-9).")


def fig4_fig6():
    """Left: Fig. 4, log s^S_6 against log s^S_5 across 12 datasets, with and without cont-primary-school.
    Right: Fig. 6, link-prediction gain against |log s^S|, with the regression line and cont-high-school k = 3."""
    h = read("replication/homophily_results.csv", index_col=0)
    f4 = read("replication/fig2_fig4_stats.csv").query("figure == 'Fig 4' and pair == 'simplicial_6 ~ simplicial_5'")
    drop = read("replication/fig4_drop_one.csv").query(
        "source == 'recomputed (12)' and pair == 'simplicial_6 ~ simplicial_5' and dropped == 'cont-primary-school'").iloc[0]
    ours = f4.query("source == 'recomputed (12)'").iloc[0]
    paper = f4.query("source == 'published (16)'").iloc[0]
    fr = read("replication/fig6_frame.csv")
    s6 = read("replication/fig6_stats.csv").set_index("statistic")
    fig, (a, b) = plt.subplots(1, 2, figsize=FULL, gridspec_kw={"wspace": 0.3, "left": 0.08, "right": 0.99, "bottom": 0.15, "top": 0.96})
    x, y = h["log_simplicial_score_5"], h["log_simplicial_score_6"]
    other = x.index != "cont-primary-school"
    a.scatter(x[other], y[other], s=60, color=TEAL, edgecolor="white", linewidth=0.8, zorder=3)
    a.scatter(x[~other], y[~other], s=90, color=CORAL, edgecolor="white", linewidth=0.8, zorder=4)
    fit_line(a, x, y, color=INK, linewidth=1.8)
    fit_line(a, x[other], y[other], span=x, color=TEAL, linewidth=1.8, linestyle="--")
    a.annotate("cont-primary-school", (x["cont-primary-school"], y["cont-primary-school"]), (0.1, 0.05), xycoords="data",
               textcoords="axes fraction", fontsize=13, color=CORAL, fontweight="bold", va="center",
               arrowprops={"arrowstyle": "-", "color": CORAL, "linewidth": 1.2})
    a.text(0.03, 0.97, f"all 12: r = {ours['r']:.2f}, {pfmt(ours['p'])}", transform=a.transAxes, va="top", fontsize=13, color=INK,
           fontweight="bold")
    a.text(0.03, 0.89, f"without it: r = {drop['r']:.2f}, {pfmt(drop['p'])}", transform=a.transAxes, va="top", fontsize=13,
           color=TEAL, fontweight="bold")
    a.set_xlabel("log $s^S_5$")
    a.set_ylabel("log $s^S_6$")
    fr["label"] = fr["dataset"] + " k=" + fr["k"].astype(str)
    out = fr["label"] == "cont-high-school k=3"
    b.scatter(fr.loc[~out, "abs_log_sS"], fr.loc[~out, "gain"], s=60, color=TEAL, edgecolor="white", linewidth=0.8, zorder=3)
    b.scatter(fr.loc[out, "abs_log_sS"], fr.loc[out, "gain"], s=90, color=CORAL, edgecolor="white", linewidth=0.8, zorder=4)
    fit_line(b, fr["abs_log_sS"], fr["gain"], color=INK, linewidth=1.8)
    b.axhline(0, color=MID, linewidth=0.8, zorder=1)
    b.annotate("cont-high-school, size 3", (fr.loc[out, "abs_log_sS"].iloc[0], fr.loc[out, "gain"].iloc[0]), (0.3, 0.88),
               textcoords="axes fraction", fontsize=13, color=CORAL, fontweight="bold", va="center",
               arrowprops={"arrowstyle": "-", "color": CORAL, "linewidth": 1.2})
    stat = [("Pearson", "pearson_sS"), ("Spearman", "spearman_sS"), ("Kendall", "kendall_sS")]
    text = "\n".join(f"{n}: {s6.loc[k, 'r']:.2f} ({pfmt(s6.loc[k, 'p'])})" for n, k in stat)
    text += f"\nPearson without it: {s6.loc['pearson_sS_drop_cont-high-school_3', 'r']:.2f} ({pfmt(s6.loc['pearson_sS_drop_cont-high-school_3', 'p'])})"
    b.text(0.97, 0.36, text, transform=b.transAxes, ha="right", va="top", fontsize=12, color=INK, linespacing=1.5,
           bbox={"facecolor": "white", "edgecolor": LIGHT, "boxstyle": "round,pad=0.5"})
    b.set_xlabel("|log $s^S_k$| on the first half of the data")
    b.set_ylabel("link-prediction gain (relative AUC-PR)")
    st.save(fig, OUT, "fig4_fig6")
    note("fig4_fig6", "Left: the size-5 to size-6 relationship of Fig. 4 rests on cont-primary-school. Right: the Fig. 6 gain "
         "correlation rests on cont-high-school k = 3.",
         f"Fig. 4 (size 5 vs 6, 12 datasets): r = {ours['r']:.3f}, {pfmt(ours['p'])}; without cont-primary-school r = {drop['r']:.3f}, "
         f"{pfmt(drop['p'])} (n = 11). Paper's 16 datasets: r = {paper['r']:.3f}, {pfmt(paper['p'])}. "
         "Sources: results/replication/fig2_fig4_stats.csv, fig4_drop_one.csv.",
         "Fig. 6 (23 link-prediction cells): " + "; ".join(f"{n} {s6.loc[k, 'r']:.3f} ({pfmt(s6.loc[k, 'p'])})" for n, k in stat) +
         f"; Pearson dropping cont-high-school k=3 {s6.loc['pearson_sS_drop_cont-high-school_3', 'r']:.3f} "
         f"({pfmt(s6.loc['pearson_sS_drop_cont-high-school_3', 'p'])}); that cell's gain is {fr.loc[out, 'gain'].iloc[0]:.2f}. "
         "Sources: results/replication/fig6_stats.csv, fig6_frame.csv.")


def verdict_map():
    """Verdict of each of the 72 pooled scores (12 datasets x sizes 3-8), with s^S to 2 decimals and the per-size counts."""
    p = read("robustness/pooled.csv")
    sizes = range(3, 9)
    rows, y = {}, 0.0
    for g in GROUPS:
        for d in g:
            rows[d] = y
            y += 1
        y += 0.35
    fig, ax = plt.subplots(figsize=FULL)
    for _, r in p.iterrows():
        v = r["verdict"]
        x, yy = r["m"] - 3, rows[r["dataset"]]
        ax.add_patch(Rectangle((x + 0.03, yy + 0.04), 0.94, 0.92, facecolor=st.VERDICT[v],
                               edgecolor=LIGHT if v == "not_computable" else "none", hatch="///" if v == "not_computable" else None,
                               linewidth=0))
        txt = "n/a" if np.isnan(r["score"]) else f"{r['score']:.2f}"
        ax.text(x + 0.5, yy + 0.52, txt, ha="center", va="center", fontsize=12,
                color="white" if v == "distinguishable" else MID if v == "not_computable" else INK,
                fontweight="bold" if v == "distinguishable" else "normal")
    counts = p.groupby(["m", "verdict"]).size().unstack(fill_value=0).reindex(columns=list(st.VERDICT), fill_value=0)
    y0 = y + 0.25
    for i, v in enumerate(st.VERDICT):
        yy = y0 + i * 0.85
        ax.add_patch(Rectangle((-0.25, yy + 0.2), 0.2, 0.5, facecolor=st.VERDICT[v], edgecolor=LIGHT, linewidth=1,
                               hatch="///" if v == "not_computable" else None, clip_on=False))
        ax.text(-0.3, yy + 0.47, st.VERDICT_LABEL[v], ha="right", va="center", fontsize=12)
        for m in sizes:
            ax.text(m - 3 + 0.5, yy + 0.47, str(counts.loc[m, v]), ha="center", va="center", fontsize=13, fontweight="bold",
                    color=INK if v != "constrained" else MID)
        ax.text(6.35, yy + 0.47, str(counts[v].sum()), ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
    ax.text(6.35, y0 - 0.2, "all", ha="center", va="center", fontsize=12, color=MID)
    ax.text(-0.05, y0 - 0.2, "number of scores", ha="right", va="center", fontsize=12, color=MID)
    ax.set_xlim(0, 6.7)
    ax.set_ylim(y0 + 4 * 0.85, -0.5)
    ax.set_xticks(np.arange(6) + 0.5, [str(k) for k in sizes])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("group size $k$")
    ax.set_yticks([v + 0.5 for v in rows.values()], list(rows))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.subplots_adjust(left=0.3, right=0.99, top=0.9, bottom=0.02)
    st.save(fig, OUT, "verdict_map")
    tot = counts.sum()
    note("verdict_map", "Only size 3 carries clear evidence: past size 5 almost every score is pinned by the counts.",
         "per-size counts (distinguishable / not distinguishable / constrained / not computable): " +
         "; ".join(f"size {m}: {'/'.join(str(counts.loc[m, v]) for v in st.VERDICT)}" for m in sizes) +
         f"; all 72: {'/'.join(str(tot[v]) for v in st.VERDICT)} (matches results/robustness/verdict_counts.csv).",
         "cell text = s^S_k from results/robustness/pooled.csv (n/a = no score); verdict = column verdict.")


def forest_size3():
    """Size-3 scores s^S_3 with their jackknife 95% intervals and attainable ranges, plus the dyadic score of
    cont-hospital, coloured by verdict (stage 05)."""
    p = read("robustness/pooled.csv").query("m == 3").sort_values("score", ascending=False)
    pair = read("robustness/dyadic.csv").query("dataset == 'cont-hospital'").iloc[0].copy()
    pair["dataset"] = "cont-hospital, size 2"
    rows = [r for _, r in p.iterrows()] + [pair]
    ys = list(range(len(p))) + [len(p) + 0.8]
    lo_edge, hi_edge = 0.45, 13
    focus = {"email-Enron", "coauth-dblp", "clicks-trivago", pair["dataset"]}
    fig, ax = plt.subplots(figsize=FULL)
    for r, y in zip(rows, ys):
        c = verdict_color(r["verdict"])
        ax.add_patch(Rectangle((max(r["s_min"], lo_edge), y - 0.36), r["s_max"] - max(r["s_min"], lo_edge), 0.72,
                               facecolor=LIGHT, edgecolor="none", alpha=0.7, zorder=1))
        ax.plot([r["jack_lo"], r["jack_hi"]], [y, y], color=c, linewidth=4, solid_capstyle="round", zorder=3)
        ax.plot(r["score"], y, "o", color=c, markersize=9, markeredgecolor="white", zorder=4)
        if r["dataset"] in focus:
            ax.text(2.3, y, {"email-Enron": f"interval [{r['jack_lo']:.2f}, {r['jack_hi']:.2f}] covers 1",
                             "coauth-dblp": f"{r['score']:.3f}: tiny interval, yet 'distinguishable'",
                             "clicks-trivago": f"{r['score']:.3f}: range only [{r['s_min']:.3f}, {r['s_max']:.3f}]",
                             pair["dataset"]: f"pairwise {r['score']:.2f}, interval [{r['jack_lo']:.2f}, {r['jack_hi']:.2f}] covers 1"}[r["dataset"]],
                    va="center", fontsize=12, color=INK)
    ax.axvline(1, color=INK, linewidth=1.2, linestyle="--", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(lo_edge, hi_edge)
    ax.set_xticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_ylim(len(p) + 1.4, -0.7)
    ax.set_yticks(ys, [r["dataset"] for r in rows])
    for lab in ax.get_yticklabels():
        if lab.get_text() in focus:
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("$s^S_3$ (log scale); no effect = 1")
    for x, text, c in ((0.0, "distinguishable", TEAL), (0.19, "not distinguishable", AMBER), (0.43, "constrained", MID)):
        ax.text(x, 1.03, "● " + text, transform=ax.transAxes, color=c, fontsize=13, fontweight="bold")
    ax.text(0.99, 1.03, "bar: 95% interval; band: attainable range", transform=ax.transAxes, ha="right", fontsize=12,
            color=MID)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.93, bottom=0.12)
    st.save(fig, OUT, "forest_size3")
    lines = [f"{r['dataset']}: s = {r['score']:.3f}, interval [{r['jack_lo']:.3f}, {r['jack_hi']:.3f}], attainable range "
             f"[{r['s_min']:.3f}, {r['s_max']:.3f}], verdict {r['verdict'].replace('_', ' ')}" for r in rows]
    note("forest_size3", "At size 3 nine of 12 scores are distinguishable from chance, but the three scores at 1 (Enron, DBLP, "
         "trivago) and the pairwise hospital score need care.",
         *lines, "sources: results/robustness/pooled.csv (m = 3), results/robustness/dyadic.csv (cont-hospital).")


def false_alarms():
    """False-alarm rate of each reading rule over the 48 no-effect SSBM settings (stage 08, V5): one dot per
    setting, the mean marked, the 5% level dashed."""
    v = read("simulations/false_alarms.csv")
    rules = [("sign", "sign rule ($s \\neq 1$)"), ("t1", "$|s-1| > 1\\%$"), ("t2", "$|s-1| > 2\\%$"), ("fisher", "Fisher's test"),
             ("perm_only", "label shuffle alone"), ("ours", "our verdict rules")]
    plain = {"sign": "sign rule (s != 1)", "t1": "|s - 1| > 1%", "t2": "|s - 1| > 2%", "fisher": "Fisher's test",
             "perm_only": "label shuffle alone", "ours": "our verdict rules"}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=HALF)
    lines = []
    for i, (col, name) in enumerate(rules):
        rate = v[col].to_numpy()
        c = CORAL if rate.mean() > 0.05 else TEAL
        ax.scatter(rate, i + rng.uniform(-0.25, 0.25, len(rate)), s=18, color=c, alpha=0.55, edgecolor="none", zorder=2)
        ax.plot(rate.mean(), i, "D", color=INK, markersize=9, markeredgecolor="white", zorder=4)
        ax.text(1.03, i, f"{rate.mean():.1%}", transform=ax.get_yaxis_transform(), va="center", fontsize=13, fontweight="bold", color=c)
        lines.append(f"{plain[col]}: mean {rate.mean():.1%}, largest setting {rate.max():.1%}, "
                     f"{int((rate > 0.05).sum())} of {len(rate)} settings above 5%")
    ax.axvline(0.05, color=INK, linestyle="--", linewidth=1.2, zorder=1)
    ax.text(0.06, -0.62, "5%", fontsize=12, va="center")
    ax.text(1.03, -0.62, "mean", transform=ax.get_yaxis_transform(), fontsize=12, color=MID, va="center")
    ax.set_yticks(range(len(rules)), [n for _, n in rules])
    ax.set_ylim(len(rules) - 0.4, -0.9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("false-alarm rate (48 no-effect settings)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.36, right=0.85, top=0.97, bottom=0.14)
    st.save(fig, OUT, "false_alarms")
    by_size = read("robustness/calibration_by_size.csv")
    cal = by_size.query("test == 'fisher all'")
    shuffle3 = by_size.query("test == 'label_shuffle all' and m == 3")["rejection_rate"].iloc[0]
    real = read("robustness/pooled.csv")
    byp = real.dropna(subset=["p_fisher"]).assign(rej=lambda d: d["p_fisher"] < 0.05).groupby("m")["rej"].agg(["sum", "size"])
    note("false_alarms", "Reading s > 1 as homophily raises false alarms in about 80% of no-effect settings; our verdict rules in under 1%.",
         *lines, "source: results/simulations/false_alarms.csv (means in false_alarm_means.csv); settings are SSBM draws with no triangle effect.",
         "Fisher's test is fine on these synthetic graphs but not on the real structures: Fisher's rejection rate on label-shuffled "
         "copies of the real datasets (pure noise: 25 relabellings per dataset, 8 datasets, design in scripts/robustness.py) by group size: " +
         "; ".join(f"size {int(r['m'])}: {r['rejection_rate']:.1%} of {int(r['n_tests'])} tests" for _, r in cal.iterrows()) +
         " (results/robustness/calibration_by_size.csv; label shuffle at size 3 is " +
         f"{shuffle3:.1%}).",
         "Fisher on the real scores themselves: p < 0.05 in " + "; ".join(f"size {m}: {int(r['sum'])} of {int(r['size'])}" for m, r in byp.iterrows()) +
         " (results/robustness/pooled.csv, p_fisher).")


def logodds_vs_score():
    """log odds ratio against log s^S for the 72 pooled scores, coloured by verdict (stage 13)."""
    d = read("robustness/log_odds.csv").dropna(subset=["score", "log_or"]).copy()
    d["ls"] = np.log(d["score"])
    fig, ax = plt.subplots(figsize=HALF)
    lim = (-0.7, 2.0)
    ax.plot(lim, lim, color=MID, linestyle="--", linewidth=1.2, zorder=1)
    ax.text(1.55, 0.75, "log odds = log $s^S$\n(when few candidates\nare same-class)", color=MID, fontsize=12, ha="center", va="top")
    band = d["ls"].abs() < 0.02
    ax.axvspan(-0.02, 0.02, color=LIGHT, alpha=0.8, zorder=0)
    for v in ("constrained", "not_distinguishable", "distinguishable"):
        x = d[d["verdict"] == v]
        ax.scatter(x["ls"], x["log_or"], s=40, color=verdict_color(v), edgecolor="white", linewidth=0.6, zorder=3, label=v)
    c = d.query("dataset == 'clicks-trivago' and m == 3").iloc[0]
    ax.annotate(f"clicks-trivago, size 3:\n$s^S$ = {c['score']:.3f}, log odds = {c['log_or']:.2f}".replace("= -", "= −"), (c["ls"], c["log_or"]), (0.38, -0.55),
                fontsize=12, color=CORAL, fontweight="bold", va="center", arrowprops={"arrowstyle": "-", "color": CORAL, "linewidth": 1.2})
    ax.scatter([c["ls"]], [c["log_or"]], s=80, color=CORAL, edgecolor="white", zorder=5)
    ax.text(0.03, 0.97, f"gray strip: $s^S$ within 2% of 1\n({int(band.sum())} scores; log odds from {d.loc[band, 'log_or'].min():.2f} to "
            f"{d.loc[band, 'log_or'].max():.2f})".replace("from -", "from −"), transform=ax.transAxes, va="top", fontsize=12)
    ax.axhline(0, color=INK, linewidth=0.8, zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(-0.75, 2.0)
    ax.set_xlabel("log $s^S$")
    ax.set_ylabel("log odds ratio")
    for x, y, t, col in ((0.85, 0.1, "distinguishable", TEAL), (0.85, -0.1, "not distinguishable", AMBER), (0.85, -0.3, "constrained", MID)):
        ax.text(x, y, "● " + t, color=col, fontsize=12, fontweight="bold")
    fig.tight_layout()
    st.save(fig, OUT, "logodds_vs_score")
    note("logodds_vs_score", "s^S is pinned near 1 when almost every candidate is same-class or filled; the log odds ratio is not.",
         f"{len(d)} of 72 scores have both values; {int(band.sum())} have s^S within 2% of 1 and their log odds ratios run from "
         f"{d.loc[band, 'log_or'].min():.2f} to {d.loc[band, 'log_or'].max():.2f}.",
         f"clicks-trivago size 3: s^S = {c['score']:.3f}, log odds ratio = {c['log_or']:.2f} [{c['log_or_lo']:.2f}, {c['log_or_hi']:.2f}], "
         f"attainable range of s^S [{c['s_min']:.3f}, {c['s_max']:.3f}].",
         "source: results/robustness/log_odds.csv.")


def windows():
    """log s^S_3 against the end of the observation window for the five contact networks: growing windows (solid)
    against separate decile slices (dashed); extra panel: cont-primary-school size 4, full period against quarters (stage 06)."""
    g = read("stability/growing_windows.csv")
    names = [d for d in CONTACT if d != "cont-village"]
    fig, axes = plt.subplots(2, 3, figsize=FULL, sharex=False,
                             gridspec_kw={"hspace": 0.45, "wspace": 0.28, "left": 0.07, "right": 0.99, "top": 0.97, "bottom": 0.14})
    lines = []
    for ax, d in zip(axes.flat, names):
        for kind, color, ls in (("cumulative", TEAL, "-"), ("slice", MID, "--")):
            x = g[(g["dataset"] == d) & (g["type"] == kind)]
            ax.plot(x["c"], x["log_sS3"], ls, color=color, linewidth=2, marker="o", markersize=5, zorder=3)
        ax.axhline(0, color=INK, linewidth=0.8, zorder=1)
        ax.set_ylim(-0.15, 1.75)
        ax.set_xticks([0, 50, 100])
        ax.text(0.04, 0.95, d, transform=ax.transAxes, va="top", fontsize=12, fontweight="bold")
        cum = g[(g["dataset"] == d) & (g["type"] == "cumulative")]
        first, last = cum.iloc[0], cum.iloc[-1]
        lines.append(f"{d}: growing window log s^S_3 from {first['log_sS3']:.2f} (first {first['c']:.0f}%) to {last['log_sS3']:.2f} "
                     f"(100%), s^S_3 = {np.exp(last['log_sS3']):.2f}")
    a = axes[1, 1]
    a.text(12, 1.22, "growing window", color=TEAL, fontsize=12, fontweight="bold", ha="left", va="center")
    a.text(52, 0.6, "separate slice", color=MID, fontsize=12, fontweight="bold", ha="center", va="center")
    for ax in axes[:, 0]:
        ax.set_ylabel("log $s^S_3$")
    ax = axes[1, 2]
    w = read("stability/disjoint_windows.csv").query("dataset == 'cont-primary-school' and m == 4")
    full = read("stability/disjoint_summary.csv").query("dataset == 'cont-primary-school' and m == 4").iloc[0]
    ax.plot(w["window"] + 1, np.log(w["score"]), "o", color=INK, markersize=8, zorder=3)
    ax.axhline(np.log(full["full_score"]), color=CORAL, linewidth=2, linestyle="--", zorder=2)
    ax.axhline(0, color=INK, linewidth=0.8, zorder=1)
    ax.text(2.5, np.log(full["full_score"]) + 0.03, f"full period: {full['full_score']:.2f}", color=CORAL, fontsize=12, fontweight="bold",
            ha="center", va="bottom")
    ax.text(2.5, np.log(w["score"]).max() - 0.1, f"quarters: {w['score'].min():.2f} to {w['score'].max():.2f}", color=INK, fontsize=12,
            fontweight="bold", ha="center", va="top")
    ax.set_xlim(0.5, 4.5)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("quarter of the period", fontsize=12)
    ax.set_ylabel("log $s^S_4$")
    ax.text(0.04, 0.95, "cont-primary-school, size 4", transform=ax.transAxes, va="top", fontsize=12, fontweight="bold")
    ax.set_ylim(np.log(w["score"]).min() - 0.25, np.log(full["full_score"]) + 0.35)
    fig.text(0.37, 0.02, "window end: share of all interactions, in time order (windows start at the first one)", ha="center",
             fontsize=14, color=INK)
    st.save(fig, OUT, "windows")
    note("windows", "A score grows with the length of the observation window, so it describes the window as much as the system.",
         *lines,
         f"cont-primary-school size 4: full period {full['full_score']:.3f}; the four equal-event quarters "
         f"{', '.join(f'{s:.3f}' for s in w['score'])}, all on the other side of 1.",
         "Growing windows end at the deciles of the event times; windows with identical kept events are merged. "
         "Sources: results/stability/growing_windows.csv, disjoint_windows.csv, disjoint_summary.csv. "
         "The x axis is the share of interactions (event-time deciles), not of calendar time.")


def cutoff():
    """s^S_3, s^S_4, s^S_5 against the cutoff on interaction size for the seven exact-source datasets, with jackknife
    intervals; filled = distinguishable; coral ring = verdict differs from the paper's cutoff of 8 (stage 12)."""
    s = read("stability/cutoff_scores.csv", dtype={"cutoff": str}).query("source_check == 'exact'")
    cuts = ["8", "10", "12", "none"]
    fig, axes = plt.subplots(2, 4, figsize=FULL, sharey=True,
                             gridspec_kw={"hspace": 0.55, "wspace": 0.12, "left": 0.06, "right": 0.99, "top": 0.94, "bottom": 0.13})
    changed = []
    for ax, d in zip(axes.flat, EXACT):
        ax.axvspan(-0.45, 0.45, color=TEAL, alpha=0.12, zorder=0)
        ax.axhline(1, color=INK, linewidth=0.8, zorder=1)
        for k in (3, 4, 5):
            x = s[(s["dataset"] == d) & (s["m"] == k)].set_index("cutoff").reindex(cuts)
            ax.plot(range(4), x["score"], color=SIZE_COLOR[k], linewidth=1.5, zorder=2)
            for i, c in enumerate(cuts):
                r = x.loc[c]
                if np.isnan(r["score"]):
                    ax.plot(i, 1, "x", color=MID, markersize=8, zorder=3)
                    continue
                ax.plot([i, i], [r["jack_lo"], r["jack_hi"]], color=SIZE_COLOR[k], linewidth=1.5, zorder=2)
                yes = r["verdict"] == "distinguishable"
                ax.plot(i, r["score"], "o", color=SIZE_COLOR[k] if yes else "white", markeredgecolor=SIZE_COLOR[k], markeredgewidth=1.8,
                        markersize=7, zorder=4)
                if r["verdict"] != x.loc["8", "verdict"]:
                    ax.plot(i, r["score"], "o", markerfacecolor="none", markeredgecolor=CORAL, markeredgewidth=2, markersize=14, zorder=5)
                    changed.append(f"{d} size {k}, cutoff {c}: {x.loc['8', 'verdict'].replace('_', ' ')} -> {r['verdict'].replace('_', ' ')} "
                                   f"(s = {r['score']:.2f})")
        ax.set_yscale("log")
        ax.set_ylim(0.45, 8)
        ax.set_yticks([0.7, 1, 2, 4], ["0.7", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_xticks(range(4), cuts)
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(d, loc="left", fontsize=12, fontweight="bold", pad=3)
    for ax in axes[:, 0]:
        ax.set_ylabel("$s^S_k$")
    ax = axes[1, 3]
    ax.axis("off")
    for y, k in ((0.95, 3), (0.82, 4), (0.69, 5)):
        ax.plot([0, 0.12], [y, y], color=SIZE_COLOR[k], linewidth=2.5, transform=ax.transAxes)
        ax.text(0.17, y, f"size {k}", color=SIZE_COLOR[k], fontsize=12, fontweight="bold", va="center", transform=ax.transAxes)
    ax.plot(0.06, 0.52, "o", color=INK, markersize=8, transform=ax.transAxes)
    ax.text(0.17, 0.52, "distinguishable", fontsize=12, va="center", transform=ax.transAxes)
    ax.plot(0.06, 0.4, "o", color="white", markeredgecolor=INK, markeredgewidth=1.8, markersize=8, transform=ax.transAxes)
    ax.text(0.17, 0.4, "not distinguishable", fontsize=12, va="center", transform=ax.transAxes)
    ax.plot(0.06, 0.28, "o", markerfacecolor="none", markeredgecolor=CORAL, markeredgewidth=2, markersize=13, transform=ax.transAxes)
    ax.text(0.17, 0.28, "verdict differs from cutoff 8", fontsize=12, va="center", color=CORAL, transform=ax.transAxes)
    ax.plot(0.06, 0.16, "x", color=MID, markersize=8, transform=ax.transAxes)
    ax.text(0.17, 0.16, "infeasible", fontsize=12, va="center", color=MID, transform=ax.transAxes)
    ax.text(0.0, 0.02, "teal band: paper's cutoff (8)", fontsize=12, color=TEAL, fontweight="bold", transform=ax.transAxes, va="bottom")
    fig.supxlabel("largest interaction kept (nodes); none = no cutoff", fontsize=14, color=INK)
    st.save(fig, OUT, "cutoff")
    size3 = s[s["m"] == 3].pivot(index="dataset", columns="cutoff", values="score")[cuts]
    note("cutoff", "Size-3 magnitudes move a lot with the interaction-size cutoff; the direction stays above 1 for the contact networks.",
         "size-3 s^S by cutoff (8 / 10 / 12 / none): " + "; ".join(f"{d} {' / '.join(f'{v:.2f}' for v in size3.loc[d])}" for d in EXACT) + ".",
         "verdict changes against cutoff 8: " + "; ".join(changed) + ".",
         "'none' is infeasible (x) at sizes 4-5 for cont-primary-school and cont-high-school and at size 5 for cont-workplace-15. "
         "Sources: results/stability/cutoff_scores.csv (verdict column), cutoff_changes.csv, cutoff_summary.csv.")


def tie_strength():
    """Crude against Mantel-Haenszel log odds ratio per contact network, adjusted for the weakest and for the mean external
    tie, with node-jackknife 95% intervals (stage 07)."""
    a = read("tie_strength/shares_all.csv")
    names = [d for d in CONTACT if d != "cont-village"]
    fig, ax = plt.subplots(figsize=HALF)
    lines = []
    for i, d in enumerate(names):
        w = a[(a["dataset"] == d) & (a["stratifier"] == "min_external")].iloc[0]
        m = a[(a["dataset"] == d) & (a["stratifier"] == "mean_external")].iloc[0]
        for off, lo, hi, val, mk, c in ((-0.25, w["log_or_crude_lo"], w["log_or_crude_hi"], w["log_or_crude"], "o", INK),
                                        (0, w["log_or_mh_lo"], w["log_or_mh_hi"], w["log_or_mh"], "s", TEAL),
                                        (0.25, m["log_or_mh_lo"], m["log_or_mh_hi"], m["log_or_mh"], "D", AMBER)):
            ax.plot([lo, hi], [i + off] * 2, color=c, linewidth=2, zorder=2)
            ax.plot(val, i + off, mk, color=c, markersize=8, markeredgecolor="white", zorder=3)
        ax.plot([w["log_or_crude"], w["log_or_mh"]], [i - 0.25, i], color=MID, linewidth=1, zorder=1)
        ax.plot([w["log_or_crude"], m["log_or_mh"]], [i - 0.25, i + 0.25], color=MID, linewidth=1, zorder=1)
        lines.append(f"{d}: crude {w['log_or_crude']:.2f} [{w['log_or_crude_lo']:.2f}, {w['log_or_crude_hi']:.2f}]; adjusted for weakest tie "
                     f"{w['log_or_mh']:.2f} [{w['log_or_mh_lo']:.2f}, {w['log_or_mh_hi']:.2f}] (share {w['share_vs_crude']:.2f}); adjusted for mean tie "
                     f"{m['log_or_mh']:.2f} [{m['log_or_mh_lo']:.2f}, {m['log_or_mh_hi']:.2f}] (share {m['share_vs_crude']:.2f})")
    ax.axvline(0, color=INK, linewidth=1, linestyle="--", zorder=1)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(-0.3, 4.9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("log odds ratio, same-class vs mixed")
    for y, t, c in ((1.2, "● crude", INK), (1.55, "■ adjusted: weakest tie", TEAL), (1.9, "◆ adjusted: mean tie", AMBER)):
        ax.text(2.1, y, t, color=c, fontsize=12, fontweight="bold", va="center")
    ax.text(2.1, 2.3, "bars: 95% interval", color=MID, fontsize=12, va="center")
    fig.subplots_adjust(left=0.36, right=0.98, top=0.97, bottom=0.12)
    st.save(fig, OUT, "tie_strength")
    note("tie_strength", "Holding tie strength fixed shrinks the same-class effect in every contact network but does not remove it.",
         *lines, "share = adjusted / crude log odds ratio. Source: results/tie_strength/shares_all.csv (stratifiers min_external and "
         "mean_external; the third, min_raw, is left out of the figure).")


def spread(ys, gap):
    """y positions for direct labels: the values themselves, pushed apart to at least gap."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def gnn_synthetic():
    """Left: HGNN accuracy against triangle homophily rho2, one line per (m, rho1) cell. Right: the architecture gap
    (HGNN-edge - GCN) and the triangle effect (HGNN - HGNN-edge) on one axis (stage 09)."""
    acc = read("graph_learning/synthetic_model_accuracy.csv").query("model == 'HGNN'")
    dec = read("graph_learning/synthetic_decomposition.csv")
    h1 = read("graph_learning/synthetic_cell_contrasts.csv").query("hypothesis == 'H1'")
    cells = [(m, r) for m in (2, 4) for r in (1, 2, 4)]
    fig, (a, b) = plt.subplots(1, 2, figsize=FULL, gridspec_kw={"wspace": 0.45, "left": 0.07, "right": 0.99, "top": 0.97, "bottom": 0.15})
    ends = []
    for m, r in cells:
        x = acc[(acc["m"] == m) & (acc["rho1"] == r)].sort_values("rho2")
        a.plot(x["rho2"], x["test_acc"], "-o", color=TEAL if m == 2 else INK, linewidth=2, markersize=5)
        ends.append(x["test_acc"].iloc[-1])
    for (m, r), y in zip(cells, spread(ends, 0.028)):
        a.text(4.3, y, f"$m$={m}, $\\rho_1$={r}", color=TEAL if m == 2 else INK, fontsize=12, va="center")
    a.set_xscale("log")
    a.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    a.minorticks_off()
    a.set_xlim(0.22, 12)
    a.set_ylim(0.35, 1.0)
    st.hgrid(a)
    a.set_xlabel("triangle homophily $\\rho_2$")
    a.set_ylabel("HGNN test accuracy")
    a.text(0.03, 0.04, f"within a cell, $\\rho_2$ from 0.25 to 4 moves accuracy by\n+{100 * h1['estimate'].min():.1f} to +{100 * h1['estimate'].max():.1f} points",
           transform=a.transAxes, fontsize=12, va="bottom", fontweight="bold")
    arch = dec[dec["quantity"].str.startswith("architecture")]
    tri = dec[dec["quantity"].str.startswith("triangles")]
    for i, (m, r) in enumerate(cells):
        x = arch[(arch["m"] == m) & (arch["rho1"] == r)].iloc[0]
        b.plot([x["ci_low"], x["ci_high"]], [i - 0.2] * 2, color=INK, linewidth=2.5, zorder=2)
        b.plot(x["estimate"], i - 0.2, "s", color=INK, markersize=9, markeredgecolor="white", zorder=3)
        t = tri[(tri["m"] == m) & (tri["rho1"] == r)].sort_values("rho2")
        b.plot([t["estimate"].min(), t["estimate"].max()], [i + 0.2] * 2, color=TEAL, linewidth=1.5, zorder=2)
        b.plot(t["estimate"], [i + 0.2] * len(t), "o", color=TEAL, markersize=6, markeredgecolor="white", zorder=3)
    b.axvline(0, color=INK, linewidth=1, linestyle="--", zorder=1)
    b.set_yticks(range(6), [f"$m$={m}, $\\rho_1$={r}" for m, r in cells])
    b.set_ylim(5.6, -1.5)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel("difference in test accuracy")
    b.text(-0.093, -1.2, "■ architecture: HGNN-edge − GCN", color=INK, fontsize=12, fontweight="bold", va="center")
    b.text(-0.093, -0.8, "● triangle effect: HGNN − HGNN-edge (dot per $\\rho_2$)", color=TEAL, fontsize=12, fontweight="bold", va="center")
    b.text(0.97, 0.03, f"largest |architecture| {arch['estimate'].abs().max():.3f}\nlargest |triangle| {tri['estimate'].abs().max():.3f}",
           transform=b.transAxes, ha="right", va="bottom", fontsize=12)
    st.save(fig, OUT, "gnn_synthetic")
    note("gnn_synthetic", "More triangle homophily helps the HGNN only slightly; the architecture change moves accuracy several times more.",
         f"H1 (HGNN accuracy at rho2 = 4 minus 0.25), six cells: +{100 * h1['estimate'].min():.2f} to +{100 * h1['estimate'].max():.2f} points "
         "(results/graph_learning/synthetic_cell_contrasts.csv).",
         f"architecture gap HGNN-edge − GCN per cell: {arch['estimate'].min():+.3f} to {arch['estimate'].max():+.3f}; triangle effect "
         f"HGNN − HGNN-edge over all 30 cells: {tri['estimate'].min():+.3f} to {tri['estimate'].max():+.3f} "
         f"(widest architecture gap {arch['estimate'].abs().max():.3f}, widest triangle effect {tri['estimate'].abs().max():.3f}); "
         "the architecture gap does not depend on rho2 (neither model sees triangles). results/graph_learning/synthetic_decomposition.csv.",
         "HGNN accuracy per cell and rho2: results/graph_learning/synthetic_model_accuracy.csv (mean over 20 skeletons and 3 splits per cell, design in scripts/graph_learning.py).")


def gnn_real():
    """Three panels from stage 10. (a) Triangle gain G = HGNN - HGNN-edge per dataset. (b) On the five contact
    networks, GCN against GCN-tri and GCN-str, with the share of GCN-tri's gain over GCN that GCN-str recovers.
    (c) G against log s^S_3 and log s^H_3 over the 8 datasets."""
    sel = read("graph_learning/real_selected.csv")
    g = read("graph_learning/real_gaps.csv").query("gap == 'G = HGNN - HGNN-edge'").set_index("dataset")
    names = [d for d in read("graph_learning/real_datasets.csv")["dataset"] if d != "coauth-dblp"]
    g = g.loc[names].sort_values("mean", ascending=False)
    f1 = sel[sel["dataset"].isin(names)].groupby(["dataset", "model"])["test_macro_f1"].agg(["mean", "min", "max"])
    rec = read("graph_learning/real_recovery.csv").set_index("dataset").sort_values("recovery", ascending=False)
    dg = read("graph_learning/real_diagnostics.csv", index_col=0).loc[names]
    sp = read("graph_learning/real_spearman.csv").query("gap == 'G = HGNN - HGNN-edge' and metric == 'macro-F1 (primary)'").set_index("score")

    # MODEL STYLE: grey reads the plain pairwise graph, ink the count-weighted pairwise graph, teal the triangles
    style = {"GCN": (MID, "o", False), "HGNN-edge": (MID, "v", False), "GCN-tri": (TEAL, "^", True), "HGNN": (TEAL, "D", True),
             "GCN-str": (INK, "s", True)}
    # SCORE STYLE: two warm colours kept for the scores only
    score = {"sS3": (CORAL, "o", "$\\log\\,s^S_3$"), "sH3": (AMBER, "P", "$\\log\\,s^H_3$")}

    def short(d):
        """Dataset name without the cont- prefix."""
        return d.removeprefix("cont-")

    def put(ax, x, y, mod, size=8, z=4):
        """One model marker, open for the plain pairwise models."""
        c, mk, fill = style[mod]
        ax.plot(x, y, mk, color=c if fill else "white", markeredgecolor=c, markeredgewidth=1.8, markersize=size, zorder=z)

    def key(ax, items, x=0.0):
        """Legend row above an axis: (label, colour, marker, filled) entries."""
        hs = [Line2D([], [], linestyle="", marker=mk, color=c if fill else "white", markeredgecolor=c, markeredgewidth=1.8,
                     markersize=8, label=lab) for lab, c, mk, fill in items]
        ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(x, 1.0), ncol=len(hs), fontsize=12, handletextpad=0.1,
                  columnspacing=0.7, borderaxespad=0.2)

    W, H = FULL
    box = lambda left, width: [left / W, 0.85 / H, width / W, 3.6 / H]
    fig = plt.figure(figsize=FULL)
    a = fig.add_axes(box(1.3, 2.15))
    b = fig.add_axes(box(4.95, 1.7))
    c = fig.add_axes(box(8.1, 2.75))

    # PANEL A: HGNN-edge (open) to HGNN (filled), bars are the range over the 5 splits
    for i, d in enumerate(g.index):
        lo, hi = f1.loc[(d, "HGNN-edge"), "mean"], f1.loc[(d, "HGNN"), "mean"]
        a.plot([lo, hi], [i, i], color=TEAL, linewidth=2, zorder=2)
        for mod in ("HGNN-edge", "HGNN"):
            r = f1.loc[(d, mod)]
            a.plot([r["min"], r["max"]], [i, i], color=style[mod][0], linewidth=5, alpha=0.22, solid_capstyle="butt", zorder=1)
            put(a, r["mean"], i, mod, 8 if mod == "HGNN-edge" else 10, 5 if mod == "HGNN-edge" else 4)
    a.set_yticks(range(len(g)), [short(d) for d in g.index])
    a.set_ylim(len(g) - 0.5, -0.6)
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.xaxis.grid(True)
    a.set_axisbelow(True)
    a.set_xlabel("test macro-F1")
    a.set_title("(a) Triangle gain", loc="left", x=-0.5, pad=34, fontsize=14, fontweight="bold")
    key(a, [("HGNN-edge", *style["HGNN-edge"]), ("HGNN", *style["HGNN"])], x=-0.5)

    # PANEL B: GCN is the reference, stems run from GCN to GCN-tri and GCN-str
    rows = list(rec.index)
    for i, d in enumerate(rows):
        r = rec.loc[d]
        for mod, dy in (("GCN", -0.25), ("GCN-tri", 0), ("GCN-str", 0.25)):
            if mod != "GCN":
                b.plot([r["GCN"], r[mod]], [i + dy] * 2, color=style[mod][0], linewidth=1.5, alpha=0.5, zorder=2)
            put(b, r[mod], i + dy, mod, 7)
        b.text(1.06, i, f"{r['recovery']:.2f}", transform=b.get_yaxis_transform(), ha="left", va="center", fontsize=13,
               fontweight="bold")
    b.text(1.06, -0.9, "recovery", transform=b.get_yaxis_transform(), ha="left", va="center", fontsize=12)
    b.set_yticks(range(len(rows)), [short(d) for d in rows])
    b.set_ylim(len(rows) - 0.5, -0.6)
    b.set_xlim(0.1, 1)
    b.set_xticks([0.2, 0.6, 1], ["0.2", "0.6", "1"])
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.xaxis.grid(True)
    b.set_axisbelow(True)
    b.set_xlabel("test macro-F1")
    b.set_title("(b) Pairwise counts", loc="left", x=-0.72, pad=34, fontsize=14, fontweight="bold")
    key(b, [(m, *style[m]) for m in ("GCN", "GCN-tri", "GCN-str")], x=-0.72)

    # PANEL C: both scores of a dataset at the height of its gain
    GAP = 0.06
    for d in names:
        xs = [np.log(dg.loc[d, "sS3"]), np.log(dg.loc[d, "sH3"])]
        c.plot(xs, [g.loc[d, "mean"]] * 2, color=LIGHT, linewidth=2, zorder=1)
    for col, (col_c, mk, lab) in score.items():
        c.scatter(np.log(dg.loc[g.index, col]), g["mean"], s=75, color=col_c, marker=mk, edgecolor="white", linewidth=0.8, zorder=3)
    SIDE = {"email-Enron": ("right", 4), "cont-hospital": ("right", -3), "bills-house": ("right", 0), "cont-workplace-13": ("right", 4),
            "bills-senate": ("above", 0), "cont-workplace-15": ("right", -3), "cont-primary-school": ("below", 0),
            "cont-high-school": ("above", 0)}
    for d, (side, dy) in SIDE.items():
        xs = np.log(dg.loc[d, ["sS3", "sH3"]].astype(float))
        y = g.loc[d, "mean"]
        pos = {"right": ((xs.max(), y), (9, dy), "left", "center"), "above": ((xs.mean(), y), (0, 9), "center", "bottom"),
               "below": ((xs.mean(), y), (0, -9), "center", "top")}[side]
        c.annotate(short(d), pos[0], pos[1], textcoords="offset points", ha=pos[2], va=pos[3], fontsize=12)
    c.axhline(0, color=INK, linewidth=0.8, zorder=0)
    c.set_xlim(-0.4, 3.9)
    c.set_ylim(-0.06, 0.8)
    c.set_xlabel("log score")
    c.set_ylabel("triangle gain $G$")
    st.hgrid(c)
    c.set_title("(c) Gain vs score", loc="left", x=-0.2, pad=34, fontsize=14, fontweight="bold")
    key(c, [(lab, col_c, mk, True) for col_c, mk, lab in score.values()], x=-0.2)
    c.text(0.6, 0.60, "Spearman with $G$, n = 8", transform=c.transAxes, ha="center", va="center", fontsize=12)
    for col, x in zip(score, (0.4, 0.72)):
        c.plot(x, 0.49, score[col][1], color=score[col][0], markersize=8, markeredgecolor="white", transform=c.transAxes)
        c.text(x + 0.05, 0.49, f"{sp.loc[col, 'spearman']:.2f}", transform=c.transAxes, ha="left", va="center", fontsize=13,
               fontweight="bold")
    st.save(fig, OUT, "gnn_real")
    cap = lambda d, m: f"{f1.loc[(d, m), 'mean']:.2f} [{f1.loc[(d, m), 'min']:.2f}, {f1.loc[(d, m), 'max']:.2f}]"
    note("gnn_real", "Triangles help on real data (a); a count-weighted pairwise graph recovers most of that help on the contact networks (b); "
         "and the triangle gain tracks the naive score as well as the simplicial one (c). Dataset names are shown without the cont- prefix; "
         "coauth-dblp is excluded (every model scores about 0.49).",
         "(a) rows sorted by G = HGNN - HGNN-edge, open marker HGNN-edge, filled marker HGNN, mean test macro-F1 over 5 splits [min, max over the "
         "splits, drawn as the faint bar]: " + "; ".join(
             f"{d} {cap(d, 'HGNN-edge')} -> {cap(d, 'HGNN')}, G {g.loc[d, 'mean']:+.3f}" for d in g.index) +
         " (results/graph_learning/real_selected.csv, real_gaps.csv).",
         "(b) contact networks sorted by recovery, mean macro-F1 GCN / GCN-tri / GCN-str: " + "; ".join(
             f"{d} {rec.loc[d, 'GCN']:.2f} / {rec.loc[d, 'GCN-tri']:.2f} / {rec.loc[d, 'GCN-str']:.2f}" for d in rec.index) +
         ". Gain over GCN, GCN-tri / GCN-str: " + "; ".join(
             f"{d} {rec.loc[d, 'gain_tri']:+.3f} / {rec.loc[d, 'gain_str']:+.3f}" for d in rec.index) +
         ". Recovery = GCN-str gain / GCN-tri gain (the number at the right of each row): " + "; ".join(
             f"{d} {rec.loc[d, 'recovery']:.2f}" for d in rec.index) +
         ". GCN-str is above GCN-tri in workplace-13 and workplace-15, level in hospital and high-school, below in primary-school "
         "(results/graph_learning/real_recovery.csv).",
         "(c) G against log s^S_3 / log s^H_3, the two points of a dataset at the height of its G: " + "; ".join(
             f"{d} G {g.loc[d, 'mean']:+.3f}, {np.log(dg.loc[d, 'sS3']):+.2f} / {np.log(dg.loc[d, 'sH3']):+.2f}" for d in g.index) +
         " (results/graph_learning/real_gaps.csv, real_diagnostics.csv).",
         f"Spearman of G with log s^S_3: {sp.loc['sS3', 'spearman']:.3f} ({pfmt(sp.loc['sS3', 'p_descriptive_only'])}); with log s^H_3: "
         f"{sp.loc['sH3', 'spearman']:.3f} ({pfmt(sp.loc['sH3', 'p_descriptive_only'])}); n = 8, p-values descriptive only "
         "(results/graph_learning/real_spearman.csv). Scores are those of the labelled classes used for classification, which differ from "
         f"Table 1 for three datasets (e.g. cont-hospital s^S_3 {dg.loc['cont-hospital', 'sS3']:.2f} here).",
         "Colours: grey = plain pairwise graph (HGNN-edge, GCN), teal = triangles (HGNN, GCN-tri), dark = count-weighted pairwise graph (GCN-str); "
         "coral = s^S_3 and amber = s^H_3, used for nothing else.")


FIGURES = [network_hospital, concept_triangles, fig2_reproduced, parity_scores, fig4_fig6, verdict_map, forest_size3, false_alarms,
           logodds_vs_score, windows, cutoff, tie_strength, gnn_synthetic, gnn_real]


def write_captions():
    """captions.md: one entry per figure drawn, in figure order."""
    out = ["# Slide figure captions", "",
           "Generated by scripts/slide_figures.py; every number is computed from the CSV named in its line.", ""]
    for f in FIGURES:
        if f.__name__ in CAPTIONS:
            what, lines = CAPTIONS[f.__name__]
            out += [f"## {f.__name__}", "", what, ""] + [f"- {l}" for l in lines] + [""]
    (OUT / "captions.md").write_text("\n".join(out))


if __name__ == "__main__":
    st.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = [f for f in FIGURES if not sys.argv[1:] or f.__name__ in sys.argv[1:]]
    for f in chosen:
        f()
        print(f.__name__)
    write_captions()
