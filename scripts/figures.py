"""The figures, drawn from the result CSVs into results/figures/.

- fig2.png, fig4.png: Figs. 2 and 4, log-log panels across datasets (published 16, in-scope 12 marked);
- fig5.png: Fig. 5, simplicial and hypergraph scores by size for clicks-trivago and cont-hospital;
- fig6.png: Fig. 6, the link-prediction gain from labels against the first-half s^S_k;
- verdict_map.png: the verdict of each of the 72 simplicial scores, with its value;
- false_alarms.png: the mean false-alarm rate of each reading rule over the 48 no-effect settings;
- log_odds.png: log odds ratio with its 95% interval by size, one panel per dataset;
- window_length.png: s^S_3 against the length of the growing window, exact-source datasets;
- cutoff.png: s^S_3 and s^S_4 against the cutoff on interaction size, exact-source datasets;
- graph_learning.png: the architecture part against the triangle part of the synthetic HGNN gain,
  and the gains from triangle weights and from tie-strength weights on the contact networks.
"""
import matplotlib
import numpy as np
import pandas as pd

from homophily import data

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = data.RESULTS
OUT = RES / "figures"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED, INK, GRID = "#c3c2b7", "#0b0b0b", "#e1e0d9"
EXACT = ["cont-hospital", "cont-workplace-13", "email-Enron", "cont-workplace-15", "cont-primary-school",
         "cont-high-school", "hosp-DAWN"]
COLOR = dict(zip(EXACT, SERIES))
VERDICTS = {"distinguishable": SERIES[0], "not_distinguishable": SERIES[1], "constrained": SERIES[2], "not_computable": GRID}


def fig2_fig4(figure, path):
    """One log-log panel per size: the published 16 datasets (soc-* marked), the fit line on their
    logs, and R^2 on the 16 and on our 12 in the title."""
    pub = pd.read_csv(data.PNAS / "Results" / "homophily_results.csv").set_index("dataset")
    fits = pd.read_csv(RES / "replication" / "fig2_fig4_stats.csv")
    fits = fits[fits["figure"] == figure]
    column = lambda name: "dyadic_score" if name == "dyadic" else name.replace("_", "_score_")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, pair in zip(axes.ravel(), fits["pair"].unique()):
        y, x = (column(s) for s in pair.split(" ~ "))
        soc = pub.index.str.startswith("soc-")
        ax.scatter(pub.loc[~soc, x], pub.loc[~soc, y], marker="+", s=80, c="black", label="12 in scope")
        ax.scatter(pub.loc[soc, x], pub.loc[soc, y], marker="x", s=50, c="grey", label="soc-* (published only)")
        d = pub[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
        d = d[(d[x] > 0) & (d[y] > 0)]
        lx, ly = np.log(d[x]), np.log(d[y])
        slope, intercept = np.polyfit(lx, ly, 1)
        xs = np.linspace(lx.min(), lx.max(), 50)
        ax.plot(np.exp(xs), np.exp(intercept + slope * xs), "k--", alpha=0.5)
        r2 = fits[fits["pair"] == pair].set_index("source")["R2"]
        ax.set_title(f"{pair}\nR2 = {r2['published (16)']:.3f} (16), {r2['recomputed (12)']:.3f} (12)", fontsize=9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig5(path):
    """Simplicial and hypergraph scores against group size for clicks-trivago and cont-hospital."""
    f = pd.read_csv(RES / "replication" / "fig5.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (dataset, g) in zip(axes, f.groupby("dataset")):
        ax.plot(g["k"], g["simplicial"], "o-", label="simplicial")
        ax.plot(g["k"], g["hypergraph"], "s--", label="hypergraph")
        ax.axhline(1, color="grey", ls=":")
        ax.set_yscale("log")
        ax.set_title(dataset)
        ax.set_xlabel("group size k")
    axes[0].set_ylabel("score")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig6(path):
    """The gain from the same-class feature against the first-half s^S_k, with the fit on |log s^S_k|."""
    frame = pd.read_csv(RES / "replication" / "fig6_frame.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, marker in ((3, "^"), (4, "s"), (5, "p")):
        g = frame[frame["k"] == k]
        ax.scatter(g["simplicial_score"], g["gain"], marker=marker, s=60,
                   c=np.where(g["simplicial_score"] > 1, "black", "grey"), label=f"size {k}")
    slope, intercept = np.polyfit(frame["abs_log_sS"], frame["gain"], 1)
    xs = np.geomspace(frame["simplicial_score"].min() * 0.9, frame["simplicial_score"].max() * 1.1, 200)
    ax.plot(xs, intercept + slope * np.abs(np.log(xs)), "k--", label="fit on |log s^S|")
    ax.axhline(0, color="grey", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("simplicial homophily score, first half of the data")
    ax.set_ylabel("gain in relative AUC-PR from node labels")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def verdict_map(path):
    """The 72 simplicial scores as a datasets x sizes grid, coloured by verdict and labelled with s^S_k."""
    p = pd.read_csv(RES / "robustness" / "pooled.csv")
    datasets = list(dict.fromkeys(p["dataset"]))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for _, r in p.iterrows():
        x, y = r["m"] - 3, datasets.index(r["dataset"])
        ax.add_patch(plt.Rectangle((x + 0.03, y + 0.03), 0.94, 0.94, color=VERDICTS[r["verdict"]]))
        text = "" if np.isnan(r["score"]) else f"{r['score']:.3f}"
        ax.text(x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=8,
                color=INK if r["verdict"] == "not_computable" else "white")
    ax.set_xlim(0, 6)
    ax.set_ylim(len(datasets), 0)
    ax.set_xticks(np.arange(6) + 0.5, [str(k) for k in range(3, 9)])
    ax.set_yticks(np.arange(len(datasets)) + 0.5, datasets)
    ax.set_xlabel("group size k")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=v.replace("_", " ")) for v, c in VERDICTS.items()]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=4)
    ax.set_title("Verdicts of the 72 simplicial scores (value shown in each cell)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def false_alarms(path):
    """The mean false-alarm rate per reading rule over the 48 no-effect settings, with the 5% level."""
    v = pd.read_csv(RES / "simulations" / "false_alarm_means.csv").set_index("rule")
    names = {"sign": "sign rule (score ≠ 1)", "t1": "|score − 1| > 1%", "t2": "|score − 1| > 2%", "fisher": "Fisher's test",
             "perm_only": "label shuffle alone", "ours": "verdict rules"}
    rates = v.loc[list(names), "rate"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(rates))[::-1]
    ax.barh(y, rates, color=SERIES[0], height=0.6)
    for yi, r in zip(y, rates):
        ax.text(max(r, 0.05) + 0.012, yi, f"{r:.1%}" if r >= 0.01 else f"{r:.2%}", va="center", color=INK)
    ax.axvline(0.05, color=INK, ls=":", lw=1)
    ax.text(0.057, -0.75, "5%", color=INK, fontsize=8)
    ax.set_yticks(y, [names[r] for r in rates.index])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel("mean false-alarm rate over 48 no-effect SSBM settings (500 draws each)")
    ax.set_title("False alarms by reading rule, no triangle effect", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def log_odds(path):
    """log r with its 95% interval by size, one panel per dataset, coloured by verdict."""
    t = pd.read_csv(RES / "robustness" / "log_odds.csv")
    colors = {"distinguishable": "black", "not_distinguishable": "tab:blue", "constrained": "tab:orange", "not_computable": "lightgrey"}
    fig, axes = plt.subplots(3, 4, figsize=(12, 8), sharex=True)
    for ax, (dataset, g) in zip(axes.ravel(), t.groupby("dataset", sort=False)):
        for _, r in g.iterrows():
            ax.errorbar(r["m"], r["log_or"], yerr=1.96 * r["se_log_or"], fmt="o", color=colors[r["verdict"]], capsize=2)
        ax.axhline(0, color="grey", ls=":")
        ax.set_title(dataset, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("group size k")
    for ax in axes[:, 0]:
        ax.set_ylabel("log odds ratio")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=v.replace("_", " ")) for v, c in colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def window_length(path):
    """s^S_3 against the length of the growing window (share of events), one line per exact-source dataset."""
    g = pd.read_csv(RES / "stability" / "growing_windows.csv")
    g = g[g["type"] == "cumulative"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for d in EXACT:
        x = g[g["dataset"] == d]
        ax.plot(x["c"], x["sS3"], "-o", color=COLOR[d], lw=2, ms=4, label=d)
    ax.axhline(1, color=MUTED, ls=":")
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1, 1.5, 2, 3, 4, 5], ["0.8", "1", "1.5", "2", "3", "4", "5"])
    ax.set_xticks(range(10, 101, 10))
    ax.set_xlabel("growing window: first c% of the events")
    ax.set_ylabel("s^S_3 (log scale)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("s^S_3 grows with the observation window in four contact networks", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cutoff(path):
    """s^S_3 and s^S_4 against the cutoff on interaction size, one line per exact-source dataset."""
    s = pd.read_csv(RES / "stability" / "cutoff_scores.csv", dtype={"cutoff": str})
    order = ["8", "10", "12", "none"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, k in zip(axes, (3, 4)):
        for d in EXACT:
            x = s[(s["dataset"] == d) & (s["m"] == k)].set_index("cutoff").reindex(order)
            ax.plot(range(4), x["score"], "-o", color=COLOR[d], lw=2, ms=4, label=d)
        ax.axhline(1, color=MUTED, ls=":")
        ax.set_xticks(range(4), order)
        ax.set_xlabel("largest interaction kept (nodes)")
        ax.set_title(f"size {k}", loc="left")
    axes[0].set_ylabel("s^S_k")
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle("Scores depend on the 8-node cutoff where large interactions exist (missing: infeasible)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def graph_learning(path):
    """Left: the synthetic architecture part (HGNN-edge - GCN) against the triangle part (HGNN -
    HGNN-edge) per cell. Right: GCN-tri - GCN and GCN-str - GCN on the five contact networks."""
    d = pd.read_csv(RES / "graph_learning" / "synthetic_decomposition.csv")
    arch = d[d["quantity"] == "architecture = HGNN-edge - GCN"].set_index(["m", "rho1", "rho2"])["estimate"]
    tri = d[d["quantity"] == "triangles G = HGNN - HGNN-edge"].set_index(["m", "rho1", "rho2"])["estimate"]
    r = pd.read_csv(RES / "graph_learning" / "real_recovery.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    for i, m in enumerate((2, 4)):
        ax.scatter(arch.xs(m, level="m"), tri.xs(m, level="m"), s=36, color=SERIES[i], edgecolor="white", linewidth=1, label=f"{m} classes")
    ax.axhline(0, color=MUTED, ls=":")
    ax.axvline(0, color=MUTED, ls=":")
    ax.set_xlabel("architecture part: HGNN-edge − GCN (accuracy)")
    ax.set_ylabel("triangle part: HGNN − HGNN-edge (accuracy)")
    ax.set_title("Synthetic: 30 cell means (m, rho1, rho2)", loc="left")
    ax.legend(frameon=False)
    ax = axes[1]
    y = np.arange(len(r))
    ax.barh(y + 0.2, r["gain_tri"], height=0.38, color=SERIES[0], label="GCN-tri − GCN (triangle weights)")
    ax.barh(y - 0.2, r["gain_str"], height=0.38, color=SERIES[1], label="GCN-str − GCN (tie-strength weights)")
    for yi, rec in zip(y, r["recovery"]):
        ax.text(0.40, yi, f"recovery {rec:.2f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(y, r["dataset"])
    ax.invert_yaxis()
    ax.set_xlabel("mean test macro-F1 gap over GCN (5 splits)")
    ax.set_title("Contact networks: gains over GCN", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
    ax.set_xlim(0, 0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig2_fig4("Fig 2", OUT / "fig2.png")
    fig2_fig4("Fig 4", OUT / "fig4.png")
    fig5(OUT / "fig5.png")
    fig6(OUT / "fig6.png")
    log_odds(OUT / "log_odds.png")
    # The summary figures use a lighter style than the paper's figures.
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "font.size": 9})
    verdict_map(OUT / "verdict_map.png")
    false_alarms(OUT / "false_alarms.png")
    window_length(OUT / "window_length.png")
    cutoff(OUT / "cutoff.png")
    graph_learning(OUT / "graph_learning.png")
    print(sorted(p.name for p in OUT.glob("*.png")))
