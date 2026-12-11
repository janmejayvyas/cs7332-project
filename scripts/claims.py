"""The claims table: one row per claim of the paper, with our verdict and its key number.

The claims are numbered C1-C9; C4-C8 are split where their parts have different verdicts. For
Figs. 4 and 6 (C4, C8), (a) is the paper's statement and (b) the robustness check the paper
states for it. Verdicts:
- confirmed: the statement holds in our data and none of our checks goes against it (a robustness
  check stated by the paper is judged in its own (b) row);
- refuted: the evidence goes against the claim;
- not distinguishable: the effect is not distinguishable from chance under our tests;
- constrained: the counts leave too little room for the claim to be assessed;
- not tested: outside what this project computes;
- reproduces, but is carried by group size: the number reproduces, but it vanishes within group size.
The key number of each row is read from its evidence file. Writes results/claims.csv.
"""
import pandas as pd

from homophily import data

RES = data.RESULTS
SOC_FLICKR_2022 = data.REPO_2022 / "EmpiricalExperiments" / "Results" / "soc-flickr"


def read(path):
    """One results CSV."""
    return pd.read_csv(RES / path)


def row(df, **where):
    """The single row of df whose columns equal the given values."""
    hit = df
    for col, val in where.items():
        hit = hit[hit[col] == val]
    return hit.iloc[0]


def key_numbers():
    """The key number of each claim, as text, from the result files."""
    checks = read("replication/checks.csv").set_index("check")
    agree = lambda c: f"{checks.loc[c, 'value']} of {checks.loc[c, 'of']}"
    fits = read("replication/fig2_fig4_stats.csv")
    r2 = lambda src: "/".join(f"{row(fits, figure='Fig 2', source=src, pair=f'hypergraph_{k} ~ dyadic')['R2']:.3f}" for k in range(3, 7))
    fig4 = lambda pair: row(fits, figure="Fig 4", source="published (16)", pair=pair)
    drop = lambda d: row(read("replication/fig4_drop_one.csv"), figure="Fig 4", source="published (16)", pair="simplicial_6 ~ simplicial_5", dropped=d)
    pooled = read("robustness/pooled.csv")
    p = lambda d, k: row(pooled, dataset=d, m=k)
    lo = read("robustness/log_odds.csv")
    windows = read("stability/disjoint_summary.csv")
    c9 = read("replication/claim_c9.csv")
    prop1 = read("simulations/prop1.csv")
    prop2 = read("simulations/prop2_summary.csv")
    fig6 = read("replication/fig6_stats.csv")
    f6 = lambda s: row(fig6, statistic=s)
    confound = read("replication/fig6_confound.csv")
    c6 = lambda s: row(confound, statistic=s)
    dy = row(read("robustness/dyadic.csv"), dataset="cont-hospital")
    flickr = [pd.read_csv(f).loc[0, "simplicial_ratio"] for f in sorted(SOC_FLICKR_2022.glob("global_homophily_part_*.csv"))]
    ch3, ch4 = p("cont-hospital", 3), p("cont-hospital", 4)
    w3, w4 = row(windows, dataset="cont-hospital", m=3), row(windows, dataset="cont-hospital", m=4)
    cl = row(lo, dataset="clicks-trivago", m=3)
    return {
        "C1": f"Table 1 values equal: {agree('table1_equal_paper')}",
        "C2": f"s^S_k and s^H_k (k = 2-8) equal the authors' file: {agree('scores_equal_authors')}",
        "C3": f"R^2 (sizes 3-6) {r2('published (16)')} on the published 16, {r2('recomputed (12)')} on our 12",
        "C4a": f"5 -> 6: r = {fig4('simplicial_6 ~ simplicial_5')['r']:.2f} (p = {fig4('simplicial_6 ~ simplicial_5')['p']:.4f}); "
               f"2 -> 3, 3 -> 4, 4 -> 5 not significant: r = {fig4('simplicial_3 ~ dyadic')['r']:.2f}, "
               f"{fig4('simplicial_4 ~ simplicial_3')['r']:.2f}, {fig4('simplicial_5 ~ simplicial_4')['r']:.2f} "
               f"(p = {fig4('simplicial_3 ~ dyadic')['p']:.2f}, {fig4('simplicial_4 ~ simplicial_3')['p']:.2f}, {fig4('simplicial_5 ~ simplicial_4')['p']:.2f})",
        "C4b": f"5 -> 6 without cont-primary-school: r = {drop('cont-primary-school')['r']:.2f} (p = {drop('cont-primary-school')['p']:.2f}); "
               f"constrained by counts: {(pooled[pooled['m'] == 5]['verdict'] == 'constrained').sum()} of 12 scores at size 5, "
               f"{(pooled[pooled['m'] == 6]['verdict'] == 'constrained').sum()} of 12 at size 6",
        "C5a": f"s^S_3 = {p('clicks-trivago', 3)['score']:.3f} in [{p('clicks-trivago', 3)['s_min']:.3f}, {p('clicks-trivago', 3)['s_max']:.3f}], "
               f"log r (the log of the odds of same-class among filled sets over the odds among all candidates) = {cl['log_or']:.2f} [{cl['log_or_lo']:.2f}, {cl['log_or_hi']:.2f}] (jackknife interval, a measure of precision; "
               f"bounded below at {cl['log_or_min']:.2f} by the counts), but the label shuffle cannot distinguish it from chance (p = {p('clicks-trivago', 3)['p_perm']:.2f}); "
               f"given the counts s^S and log r are monotone functions of the same quantity, so the scale changes appearance, not evidence",
        "C5b": f"s^S_3 = {p('email-Enron', 3)['score']:.3f}, q = {p('email-Enron', 3)['q_perm']:.2f}",
        "C5c": f"s^S_3 = {p('coauth-dblp', 3)['score']:.3f}, q = {p('coauth-dblp', 3)['q_perm']:.4f}, "
               f"jackknife [{p('coauth-dblp', 3)['jack_lo']:.3f}, {p('coauth-dblp', 3)['jack_hi']:.3f}]",
        "C5d": f"The 2022 version of this dataset (10 groups, different construction) gave {min(flickr):.2f}–{max(flickr):.2f}; "
               f"the PNAS version cannot be checked",
        "C6a": f"s_2 = {dy['score']:.3f}, shuffle p = {dy['p_perm']:.3f} (q = {dy['q_perm']:.3f}), "
               f"jackknife [{dy['jack_lo']:.3f}, {dy['jack_hi']:.3f}] around the null mean {dy['null_mean']:.3f}; Fisher p = {dy['p_fisher']:.3f}",
        "C6b": f"s^S_3 = {ch3['score']:.3f}, s^S_4 = {ch4['score']:.3f}, q = {ch3['q_perm']:.4f} and {ch4['q_perm']:.4f}; "
               f"windows on the same side: {w3['same_side']} and {w4['same_side']} of 4",
        "C7a": f"Type I: s^H_3 = {prop1.loc[0, 'sH3_mean']:.3f}, s^S_3 = {prop1.loc[0, 'sS3_mean']:.3f}; "
               f"Type II: s^H_3 = {prop1.loc[1, 'sH3_mean']:.3f}, s^S_3 = {prop1.loc[1, 'sS3_mean']:.3f}",
        "C7b": f"correct sign in {prop2['correct_sign'].sum()} of {prop2['nonnull_cells'].sum()} non-null cells",
        "C8a": f"Pearson r = {f6('pearson_sS')['r']:.3f} (p = {f6('pearson_sS')['p']:.3f}), against {f6('pearson_sH')['r']:.3f} "
               f"(p = {f6('pearson_sH')['p']:.2f}) for s^H; given group size r = {c6('partial_given_size')['r']:.2f} (p = {c6('partial_given_size')['p']:.2f})",
        "C8b": f"main reason, group size: |log s^S_k| and the gain both fall with k, and within size 3, 4, 5 r = "
               f"{c6('within_size_3')['r']:.2f}, {c6('within_size_4')['r']:.2f}, {c6('within_size_5')['r']:.2f} "
               f"(p = {c6('within_size_3')['p']:.2f}, {c6('within_size_4')['p']:.2f}, {c6('within_size_5')['p']:.2f}); "
               f"given size r = {c6('partial_given_size')['r']:.2f} (p = {c6('partial_given_size')['p']:.2f}); "
               f"dataset means r = {c6('dataset_means')['r']:.2f} (p = {c6('dataset_means')['p']:.2f}, n = {c6('dataset_means')['n']}); "
               f"cluster bootstrap over datasets for the pooled r: [{c6('pooled_cluster_bootstrap')['lo']:.2f}, {c6('pooled_cluster_bootstrap')['hi']:.2f}]; "
               f"also Spearman p = {f6('spearman_sS')['p']:.2f}, Kendall p = {f6('kendall_sS')['p']:.2f}; "
               f"without cont-high-school k = 3: r = {f6('pearson_sS_drop_cont-high-school_3')['r']:.2f} (p = {f6('pearson_sS_drop_cont-high-school_3')['p']:.2f})",
        "C9": f"holds in {row(c9, source='published (16)', count='holds')['n']} of {row(c9, source='published (16)', count='pairwise_homophily')['n']} "
              f"(published) and {row(c9, source='recomputed (12)', count='holds')['n']} of {row(c9, source='recomputed (12)', count='pairwise_homophily')['n']} (ours)",
    }


CLAIMS = [
    ("C1", "The data are as described in Table 1 (nodes, classes, groups by size, time steps)", "Table 1",
     "confirmed", False, "results/replication/table1.csv; results/replication/checks.csv"),
    ("C2", "The published homophily scores are correctly computed from the data", "Eqs. 1-4; results file",
     "confirmed", False, "results/replication/homophily_results.csv; results/replication/checks.csv"),
    ("C3", "Hypergraph homophily is largely explained by dyadic homophily", "Fig. 2",
     "confirmed", False, "results/replication/fig2_fig4_stats.csv"),
    ("C4a", "Simplicial scores are not significantly correlated with the dyadic score or across consecutive sizes (all four panels, 2 -> 3 to 5 -> 6)", "Fig. 4",
     "refuted", False, "results/replication/fig2_fig4_stats.csv"),
    ("C4b", "The 5 -> 6 panel is not significant even when outliers are removed", "Fig. 4",
     "confirmed", False, "results/replication/fig4_drop_one.csv"),
    ("C5a", "Triadic anti-homophily in clicks-trivago", "Section 2.3",
     "constrained", False, "results/robustness/pooled.csv; results/robustness/log_odds.csv"),
    ("C5b", "Triadic anti-homophily in email-Enron", "Section 2.3",
     "not distinguishable", False, "results/robustness/pooled.csv"),
    ("C5c", "Triadic anti-homophily in coauth-dblp", "Section 2.3",
     "confirmed", True, "results/robustness/pooled.csv"),
    ("C5d", "Triadic anti-homophily in soc-flickr", "Section 2.3",
     "not tested", False, "data/raw/SimplicialHomophily/EmpiricalExperiments/Results/soc-flickr/"),
    ("C6a", "cont-hospital: dyadic anti-homophily", "Fig. 5",
     "not distinguishable", False, "results/robustness/dyadic.csv"),
    ("C6b", "cont-hospital: homophily at sizes 3-4", "Fig. 5",
     "confirmed", False, "results/robustness/pooled.csv"),
    ("C7a", "Prop. 1: the hypergraph score errs in both directions (Type I and Type II)", "Section 2; SI",
     "confirmed", False, "results/simulations/prop1.csv"),
    ("C7b", "Prop. 2: the simplicial score exceeds 1 exactly when there is higher-order homophily (SSBM)", "Section 2; SI",
     "confirmed", True, "results/simulations/prop2_summary.csv"),
    ("C8a", "Simplicial homophily predicts the gain from node labels in higher-order link prediction (r = 0.415)", "Fig. 6",
     "reproduces, but is carried by group size", False, "results/replication/fig6_stats.csv; results/replication/fig6_confound.csv"),
    ("C8b", "The Fig. 6 effect holds when removing outliers and under Spearman and Kendall correlation", "Fig. 6",
     "refuted", False, "results/replication/fig6_stats.csv; results/replication/fig6_confound.csv"),
    ("C9", "With pairwise homophily, the hypergraph score on triangles exceeds the simplicial score", "Section 2.3",
     "confirmed", False, "results/replication/claim_c9.csv"),
]


if __name__ == "__main__":
    keys = key_numbers()
    out = pd.DataFrame([{"id": i, "claim": c, "where": w, "verdict": v, "key_number": keys[i], "evidence": e, "provisional": pr}
                        for i, c, w, v, pr, e in CLAIMS])
    out.to_csv(RES / "claims.csv", index=False)
    print(out[["id", "verdict", "provisional", "key_number"]].to_string())
