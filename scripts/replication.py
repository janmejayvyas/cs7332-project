"""Replication of the paper: Table 1, the scores of sizes 2-8, Figs. 2, 4, 5 and 6, and link prediction.

Scores. For each of the 12 datasets the filled k-sets come from the authors' ScoreData files and
the closed (candidate) k-sets are built here. s^H uses the authors' code baseline (labelled nodes
in some filled k-set); the paper's baseline (all labelled nodes, Eq. 1) is a sensitivity check.

Figs. 2, 4 and 5. Log-log fits across datasets, as in the authors' analysis notebook, on the
authors' published scores of all 16 datasets ("published (16)", with four soc-* rows that cannot
be recomputed here) and on our 12 ("recomputed (12)").

Link prediction (Section 3, Fig. 6). For 10 datasets x sizes 3-5: which closed-but-unfilled k-sets
of the first part of the data fill later, predicted with and without a same-class feature. Six
cells have no positive candidate to fit on and bills-senate k = 5 has none to test on, which leaves
the 23 cells of Fig. 6. coauth-dblp k = 3 is run again with the 2022 labels, which line up with its
events. The x-axis of Fig. 6 is |log s^S_k| of the first-half complex.

Writes results/replication/: table1.csv, homophily_results.csv (the authors' format),
homophily_results_paper_baseline.csv, counts.csv (N, F, Nc, Fc behind each s^S_k, its attainable
range and log odds ratio), fig2_fig4_stats.csv, fig4_drop_one.csv, fig5.csv, claim_c9.csv,
claim_c9_datasets.csv, linkprediction_results.csv, coauth_aligned.csv,
homophily_results_training.csv, fig6_frame.csv, fig6_stats.csv, fig6_confound.csv (Fig. 6 within group
size, given group size, by dataset and with a bootstrap over datasets), and checks.csv (how many of our
numbers equal the paper's Table 1 and the authors' result files). Link-prediction cells are cached
in data/cache/replication/.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from homophily import data, linkpred, scores

OUT = data.RESULTS / "replication"
CACHE = data.CACHE / "replication"
PUBLISHED = data.PNAS / "Results"
CELLS = [(d, k) for d in data.LP_DATASETS for k in (3, 4, 5)]
np.seterr(all="ignore")
warnings.filterwarnings("ignore")

# Table 1 and Table S1 of the paper: nodes, classes, filled sets of sizes 2-8, time steps.
TABLE1_COLUMNS = ["nodes", "classes", "edges", "triangles", "tetrahedra", "size5", "size6", "size7", "size8", "time_steps"]
PAPER_TABLE1 = {
    "cont-village": [46, 5, 327, 582, 572, 386, 175, 46, 5, None],
    "cont-hospital": [81, 5, 1380, 6078, 9985, 7802, 3413, 838, 90, 12605],
    "cont-workplace-13": [100, 5, 3545, 14593, 16929, 11600, 5000, 1271, 145, 20129],
    "email-Enron": [148, 2, 1298, 2076, 2285, 1639, 739, 191, 22, 10788],
    "cont-workplace-15": [232, 12, 13844, 59532, 74909, 54077, 24480, 6412, 739, 21536],
    "cont-primary-school": [242, 11, 14990, 102270, 188994, 161182, 72983, 18205, 1993, 3124],
    "bills-senate": [294, 2, 17691, 103446, 127887, 85896, 36204, 8900, 977, 4975],
    "cont-high-school": [332, 9, 26788, 105907, 182849, 177247, 97456, 28705, 3557, 8938],
    "bills-house": [1494, 2, 101066, 226725, 230127, 151852, 64409, 15960, 1759, 4871],
    "hosp-DAWN": [2558, 364, 87150, 340364, 420503, 257976, 98017, 22141, 2279, 32],
    "coauth-dblp": [105256, 2, 267332, 236507, 140513, 62719, 20016, 4018, 380, 55],
    "clicks-trivago": [172738, 160, 662337, 677434, 512995, 287421, 109780, 25286, 2642, None]}


# SCORES

def score_dataset(dataset):
    """Table 1 row, the two score rows and the counts of one dataset, and for each size whether our
    closed k-sets equal the authors' skeleton file."""
    labels = data.score_labels(dataset)
    filled = {k: data.score_filled(dataset, k) for k in range(2, 9)}
    closed = {k: scores.as_array(scores.closed_sets(scores.as_set(filled[k - 1]), k), k) for k in range(3, 9)}
    # Table 1 mixes email-Enron's two label files: 148 nodes from the link-prediction file used for
    # the scores, but 2 classes from the ScoreData file, which leaves out node 91 and its code 2.
    classes = data.read_labels(data.PNAS / "ScoreData" / dataset / "labels.csv").values()
    table1 = {"dataset": dataset, "nodes": len(labels), "classes": len(set(classes)),
              "edges": len(filled[2]), "triangles": len(filled[3]), "tetrahedra": len(filled[4])}
    table1 |= {f"size{k}": len(filled[k]) for k in range(5, 9)}
    table1["time_steps"] = data.score_time_steps(dataset)
    code = {"dataset": dataset} | scores.homophily_table(filled, closed, labels, baseline="code")
    paper = {"dataset": dataset} | scores.homophily_table(filled, closed, labels, baseline="paper")
    rows, equal = [], []
    for k in range(3, 9):
        c = scores.counts(filled[k], closed[k], labels)
        pi = np.float64(c["Nc"]) / c["N"]
        lo, hi = scores.bounds(c["N"], c["F"], pi)
        a = np.float64(c["Fc"]) / c["F"]
        rows.append({"dataset": dataset, "k": k, **c, "score": code[f"simplicial_score_{k}"], "s_min": lo, "s_max": hi,
                     "log_odds_ratio": np.log(scores.odds_ratio(a, pi))})
        authors = data.score_skeleton(dataset, k)
        equal.append(np.array_equal(closed[k], authors[np.lexsort(authors.T[::-1])]))
    return table1, code, paper, rows, equal


# FIGS. 2, 4 AND 5

def panels():
    """Fig. 2 plots log s^H_k against log s_2; Fig. 4 plots log s^S_k against the size below (k = 3..6)."""
    out = [("Fig 2", f"hypergraph_score_{k}", "dyadic_score") for k in range(3, 7)]
    out += [("Fig 4", f"simplicial_score_{k}", "dyadic_score" if k == 3 else f"simplicial_score_{k - 1}") for k in range(3, 7)]
    return out


def pair_name(y, x):
    """Panel label, e.g. "simplicial_4 ~ simplicial_3"."""
    return f"{y.replace('_score', '')} ~ {x.replace('_score', '')}"


def log_pair(df, x, y):
    """Log scores of one panel, keeping datasets where both scores are finite and positive."""
    d = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    d = d[(d[x] > 0) & (d[y] > 0)]
    return np.log(d[x]), np.log(d[y])


def fit(df, x, y):
    """Pearson r, R^2 and p, Spearman rho and p, and the range of r when one dataset is left out."""
    lx, ly = log_pair(df, x, y)
    r, p = stats.pearsonr(lx, ly)
    rho, p_rho = stats.spearmanr(lx, ly)
    loo = [stats.pearsonr(lx.drop(i), ly.drop(i))[0] for i in lx.index]
    return {"n": len(lx), "r": r, "R2": r * r, "p": p, "spearman": rho, "p_spearman": p_rho,
            "r_loo_min": min(loo), "r_loo_max": max(loo)}


def drop_one(df, x, y):
    """Pearson r and p of one panel without each dataset in turn."""
    lx, ly = log_pair(df, x, y)
    rows = []
    for i in lx.index:
        r, p = stats.pearsonr(lx.drop(i), ly.drop(i))
        rows.append({"dropped": i, "n": len(lx) - 1, "r": r, "p": p})
    return rows


def claim_c9(df, source):
    """Among datasets with pairwise homophily (s_2 > 1), those where s^H_3 > s^S_3."""
    d = pd.DataFrame({"source": source, "dataset": df.index, "dyadic_score": df["dyadic_score"],
                      "hypergraph_score_3": df["hypergraph_score_3"], "simplicial_score_3": df["simplicial_score_3"]})
    d["pairwise_homophily"] = d["dyadic_score"] > 1
    d["holds"] = d["pairwise_homophily"] & (d["hypergraph_score_3"] > d["simplicial_score_3"])
    return d


# LINK PREDICTION

def stage_data(events, times, start, mid, end, k):
    """Candidates, features and outcomes of one stage: history [start, mid), outcomes [mid, end)."""
    hist_events = linkpred.window(events, times, start, mid)
    cands = linkpred.candidates(hist_events, k)
    y = linkpred.outcomes(cands, linkpred.window(events, times, mid, end), k)
    return cands, linkpred.features(cands, linkpred.history(hist_events), k), y


def run_cell(dataset, k, aligned):
    """Relative AUC-PR of one cell with and without the same-class feature (Section 3)."""
    events, times = data.lp_events(dataset)
    t0, t25, t50, t1 = linkpred.cutoffs(times)
    labels = data.lp_labels(dataset, aligned)
    fit_stage = stage_data(events, times, t0, t25, t50, k)
    if fit_stage[2].sum() == 0:
        return [{"k": k, "dataset": dataset, "homophily_feature": h, "n_fit": len(fit_stage[2]), "n_fit_pos": 0} for h in (True, False)]
    test = stage_data(events, times, t0, t50, t1, k)
    rows = []
    for homophily in (True, False):
        X_fit, X_test = fit_stage[1], test[1]
        if homophily:
            X_fit = np.column_stack([X_fit, linkpred.same_class_feature(fit_stage[0], labels)])
            X_test = np.column_stack([X_test, linkpred.same_class_feature(test[0], labels)])
        prob = linkpred.fit_predict(X_fit, fit_stage[2], X_test)
        rows.append({"k": k, "dataset": dataset, "homophily_feature": homophily,
                     "rel_auc_pr": linkpred.relative_auc_pr(test[2], prob), "baseline": test[2].mean(),
                     "n_fit": len(fit_stage[2]), "n_fit_pos": int(fit_stage[2].sum()),
                     "n_test": len(test[2]), "n_test_pos": int(test[2].sum())})
    return rows


def run_training(dataset):
    """Scores of the first-half complex (events in [t0, q50)), and whether its filled and closed
    k-sets equal the authors' training files."""
    events, times = data.lp_events(dataset)
    t0, _, t50, _ = linkpred.cutoffs(times)
    hist = linkpred.window(events, times, t0, t50)
    filled = {k: scores.filled_sets(hist, k) for k in range(2, 6)}
    closed = {k: scores.closed_sets(filled[k - 1], k) for k in range(3, 6)}
    row = {"dataset": dataset}
    row |= scores.homophily_table({k: scores.as_array(s, k) for k, s in filled.items()},
                                  {k: scores.as_array(s, k) for k, s in closed.items()}, data.lp_labels(dataset))
    folder = data.PNAS / "LinkPredictionData" / dataset
    for k in range(2, 6):
        row[f"filled_equal_{k}"] = filled[k] == scores.as_set(data.read_ksets(folder / f"size-{k}-training.csv"))
    for k in range(3, 6):
        row[f"closed_equal_{k}"] = closed[k] == scores.as_set(data.read_ksets(folder / f"skeleton-size-{k}-training.csv"))
    return [row]


def unit_path(unit):
    """The cache file of one unit: a cell, or a first-half complex."""
    kind, dataset, k, aligned = unit
    if kind == "training":
        return CACHE / f"training_{dataset}.csv"
    return CACHE / f"{dataset}_k{k}{'_aligned' if aligned else ''}.csv"


def run_unit(unit):
    """Run one unit and write its CSV."""
    kind, dataset, k, aligned = unit
    rows = run_training(dataset) if kind == "training" else run_cell(dataset, k, aligned)
    pd.DataFrame(rows).to_csv(unit_path(unit), index=False)
    print(unit_path(unit).name, flush=True)


def fig6_frame(lp, training):
    """One row per cell with a test score: the gain from the same-class feature and |log s^S_k|,
    |log s^H_k| of the first-half complex."""
    w = lp.pivot_table(index=["dataset", "k"], columns="homophily_feature", values="rel_auc_pr").dropna().reset_index()
    t = training.set_index("dataset")
    w["gain"] = w[True] - w[False]
    w["simplicial_score"] = [t.loc[d, f"simplicial_score_{k}"] for d, k in zip(w["dataset"], w["k"])]
    w["hypergraph_score"] = [t.loc[d, f"hypergraph_score_{k}"] for d, k in zip(w["dataset"], w["k"])]
    w["abs_log_sS"] = np.abs(np.log(w["simplicial_score"]))
    w["abs_log_sH"] = np.abs(np.log(w["hypergraph_score"]))
    return w[["dataset", "k", "gain", "simplicial_score", "hypergraph_score", "abs_log_sS", "abs_log_sH"]]


def pearson(frame, x, statistic, dropped=""):
    """Pearson r, p and R^2 of the gain against one x column."""
    r, p = stats.pearsonr(frame[x], frame["gain"])
    return {"statistic": statistic, "r": r, "p": p, "r2": r * r, "n": len(frame), "dropped": dropped}


def fig6_stats(frame, aligned_frame):
    """The paper's Pearson r, the s^H version, rank correlations, drop-one and leave-one-out."""
    rows = [pearson(frame, "abs_log_sS", "pearson_sS"), pearson(frame, "abs_log_sH", "pearson_sH")]
    rho, p = stats.spearmanr(frame["abs_log_sS"], frame["gain"])
    rows.append({"statistic": "spearman_sS", "r": rho, "p": p, "n": len(frame)})
    tau, p = stats.kendalltau(frame["abs_log_sS"], frame["gain"])
    rows.append({"statistic": "kendall_sS", "r": tau, "p": p, "n": len(frame)})
    keep = ~((frame["dataset"] == "cont-high-school") & (frame["k"] == 3))
    rows.append(pearson(frame[keep], "abs_log_sS", "pearson_sS_drop_cont-high-school_3", "cont-high-school k=3"))
    loo = [pearson(frame.drop(i), "abs_log_sS", "", f"{frame.loc[i, 'dataset']} k={frame.loc[i, 'k']}") for i in frame.index]
    lo, hi = min(loo, key=lambda r: r["r"]), max(loo, key=lambda r: r["r"])
    rows.append(lo | {"statistic": "pearson_sS_loo_min"})
    rows.append(hi | {"statistic": "pearson_sS_loo_max"})
    rows.append(pearson(aligned_frame, "abs_log_sS", "pearson_sS_coauth_aligned", ""))
    return pd.DataFrame(rows)


def partial_corr(frame, x, y, by):
    """Pearson r and p of x and y after removing the mean of each level of `by` from both (the
    partial correlation given group size); the p-value uses n - 2 - (levels - 1) degrees of freedom."""
    rx, ry = x - x.groupby(by).transform("mean"), y - y.groupby(by).transform("mean")
    r = np.corrcoef(rx, ry)[0, 1]
    df = len(frame) - 1 - by.nunique()
    t = r * np.sqrt(df / (1 - r * r))
    return r, 2 * stats.t.sf(abs(t), df)


def fig6_confound(frame, draws=10000, seed=20261114):
    """Fig. 6 against group size: Pearson r within each size k, the partial correlation given k,
    the correlation of the dataset means, and a percentile interval for the pooled r from a cluster
    bootstrap that resamples whole datasets (the 23 cells are not independent). Both |log s^S_k| and
    the gain fall with k, so the pooled r mixes the size effect with any effect within a size."""
    rows = []
    for k, g in frame.groupby("k"):
        r, p = stats.pearsonr(g["abs_log_sS"], g["gain"])
        rows.append({"statistic": f"within_size_{k}", "r": r, "p": p, "n": len(g)})
    r, p = partial_corr(frame, frame["abs_log_sS"], frame["gain"], frame["k"])
    rows.append({"statistic": "partial_given_size", "r": r, "p": p, "n": len(frame)})
    means = frame.groupby("dataset")[["abs_log_sS", "gain"]].mean()
    r, p = stats.pearsonr(means["abs_log_sS"], means["gain"])
    rows.append({"statistic": "dataset_means", "r": r, "p": p, "n": len(means)})
    rng = np.random.default_rng(seed)
    by_dataset = {d: g for d, g in frame.groupby("dataset")}
    names = list(by_dataset)
    boot = np.array([stats.pearsonr(*pd.concat([by_dataset[names[i]] for i in rng.integers(len(names), size=len(names))])[["abs_log_sS", "gain"]].T.values)[0]
                     for _ in range(draws)])
    rows.append({"statistic": "pooled_cluster_bootstrap", "r": stats.pearsonr(frame["abs_log_sS"], frame["gain"])[0], "n": len(frame),
                 "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5), "share_le_0": (boot <= 0).mean()})
    return pd.DataFrame(rows)


# CHECKS AGAINST THE PAPER AND THE AUTHORS' FILES

def agreeing(ours, ref, rel=0.0, abs_=None):
    """The number of aligned values that agree: both missing, equal, within rel * |ref|, or within abs_."""
    o, r = np.asarray(ours, dtype=float).ravel(), np.asarray(ref, dtype=float).ravel()
    close = np.abs(o - r) <= (abs_ + 1e-12 if abs_ is not None else rel * np.abs(r))
    return int((np.isnan(o) & np.isnan(r)).sum() + (close | (o == r)).sum())


def checks(equal, training):
    """Our Table 1 against the paper's, and our scores, closed sets and link-prediction results
    against the authors' files: (check, agreeing values, values compared)."""
    t1 = pd.read_csv(OUT / "table1.csv").set_index("dataset").loc[list(PAPER_TABLE1), TABLE1_COLUMNS]
    paper = pd.DataFrame.from_dict(PAPER_TABLE1, orient="index", columns=TABLE1_COLUMNS)
    ours = pd.read_csv(OUT / "homophily_results.csv").set_index("dataset")
    pub = pd.read_csv(PUBLISHED / "homophily_results.csv").set_index("dataset").loc[ours.index]
    tr = pd.read_csv(OUT / "homophily_results_training.csv").set_index("dataset")
    pub_tr = pd.read_csv(PUBLISHED / "homophily_results_training.csv").set_index("dataset")
    filled = pub_tr.notna().to_numpy()
    lp = pd.read_csv(OUT / "linkprediction_results.csv").set_index(["k", "dataset", "homophily_feature"])
    pub_lp = pd.read_csv(PUBLISHED / "linkprediction_results.csv").set_index(["k", "dataset", "homophily_feature"])
    lp = lp.loc[pub_lp.index]
    rows = [("table1_equal_paper", agreeing(t1, paper.astype(float)), t1.size),
            ("scores_equal_authors", agreeing(ours[pub.columns], pub, rel=1e-9), pub.size),
            ("closed_sets_equal_authors", int(sum(equal)), len(equal)),
            ("training_complexes_equal_authors", int(training.to_numpy().sum()), training.size),
            ("training_scores_equal_authors", agreeing(tr.loc[pub_tr.index, pub_tr.columns].to_numpy()[filled],
                                                       pub_tr.to_numpy()[filled], rel=1e-9), int(filled.sum())),
            ("linkpred_baseline_equal_authors", agreeing(lp["baseline"], pub_lp["baseline"], rel=1e-9), len(pub_lp)),
            ("linkpred_auc_within_0.001_of_authors", agreeing(lp["rel_auc_pr"], pub_lp["rel_auc_pr"], abs_=1e-3), len(pub_lp))]
    return pd.DataFrame(rows, columns=["check", "value", "of"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    with Pool(len(data.DATASETS)) as pool:
        results = pool.map(score_dataset, data.DATASETS)
    pd.DataFrame([r[0] for r in results]).convert_dtypes().to_csv(OUT / "table1.csv", index=False)
    pd.DataFrame([r[1] for r in results]).to_csv(OUT / "homophily_results.csv", index=False)
    pd.DataFrame([r[2] for r in results]).to_csv(OUT / "homophily_results_paper_baseline.csv", index=False)
    pd.DataFrame([row for r in results for row in r[3]]).to_csv(OUT / "counts.csv", index=False)
    equal = [e for r in results for e in r[4]]

    tables = {"published (16)": pd.read_csv(PUBLISHED / "homophily_results.csv").set_index("dataset"),
              "recomputed (12)": pd.read_csv(OUT / "homophily_results.csv").set_index("dataset")}
    rows, drops = [], []
    for source, df in tables.items():
        for figure, y, x in panels():
            rows.append({"figure": figure, "source": source, "pair": pair_name(y, x), **fit(df, x, y)})
            drops += [{"figure": figure, "source": source, "pair": pair_name(y, x), **r} for r in drop_one(df, x, y)]
    pd.DataFrame(rows).to_csv(OUT / "fig2_fig4_stats.csv", index=False)
    pd.DataFrame(drops).to_csv(OUT / "fig4_drop_one.csv", index=False)
    ours = tables["recomputed (12)"]
    fig5 = []
    for dataset in ("clicks-trivago", "cont-hospital"):
        for k in range(2, 6):
            s = "dyadic_score" if k == 2 else f"simplicial_score_{k}"
            h = "dyadic_score" if k == 2 else f"hypergraph_score_{k}"
            fig5.append({"dataset": dataset, "k": k, "simplicial": ours.loc[dataset, s], "hypergraph": ours.loc[dataset, h]})
    pd.DataFrame(fig5).to_csv(OUT / "fig5.csv", index=False)
    c9 = pd.concat([claim_c9(df, s) for s, df in tables.items()])
    c9.to_csv(OUT / "claim_c9_datasets.csv", index=False)
    summary = [{"source": s, "count": c, "n": int(g[c].sum())} for s, g in c9.groupby("source", sort=False)
               for c in ("pairwise_homophily", "holds")]
    pd.DataFrame(summary).to_csv(OUT / "claim_c9.csv", index=False)

    units = [("cell", d, k, False) for d, k in CELLS] + [("cell", "coauth-dblp", 3, True)]
    units += [("training", d, None, False) for d in data.LP_DATASETS]
    todo = sorted([u for u in units if not unit_path(u).exists()], key=lambda u: u[1] != "hosp-DAWN")
    print(f"link prediction: {len(todo)} of {len(units)} units to run", flush=True)
    with Pool(24) as pool:
        pool.map(run_unit, todo, chunksize=1)
    lp = pd.concat([pd.read_csv(unit_path(("cell", d, k, False))) for d, k in CELLS], ignore_index=True)
    lp.to_csv(OUT / "linkprediction_results.csv", index=False)
    aligned = pd.read_csv(unit_path(("cell", "coauth-dblp", 3, True)))
    w = aligned.set_index("homophily_feature")["rel_auc_pr"]
    pd.DataFrame([{"k": 3, "dataset": "coauth-dblp", "labels": "2022 repository", "rel_auc_pr_with": w[True],
                   "rel_auc_pr_without": w[False], "gain": w[True] - w[False]}]).to_csv(OUT / "coauth_aligned.csv", index=False)
    tr = pd.concat([pd.read_csv(unit_path(("training", d, None, False))) for d in data.LP_DATASETS], ignore_index=True)
    same = [c for c in tr.columns if c.startswith(("filled_equal", "closed_equal"))]
    tr.drop(columns=same).to_csv(OUT / "homophily_results_training.csv", index=False)
    training = pd.read_csv(OUT / "homophily_results_training.csv")
    frame = fig6_frame(lp, training)
    aligned_lp = pd.concat([lp[lp["dataset"] != "coauth-dblp"], aligned])
    frame.to_csv(OUT / "fig6_frame.csv", index=False)
    fig6_stats(frame, fig6_frame(aligned_lp, training)).to_csv(OUT / "fig6_stats.csv", index=False)
    fig6_confound(frame).to_csv(OUT / "fig6_confound.csv", index=False)

    check = checks(equal, tr[same])
    check.to_csv(OUT / "checks.csv", index=False)
    print(pd.read_csv(OUT / "fig2_fig4_stats.csv").round(4).to_string())
    print(pd.read_csv(OUT / "fig6_stats.csv").round(4).to_string())
    print(pd.read_csv(OUT / "fig6_confound.csv").round(4).to_string())
    print(check.to_string())
