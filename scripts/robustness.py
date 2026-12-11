"""Are the scores distinguishable from chance? Verdicts for the 72 simplicial scores and the 12 dyadic
scores, the calibration of the p-values, and the log odds ratio.

Simplicial scores: the 12 datasets x sizes 3-8, with the candidates and filled sets of the
replication (k-sets with an unlabelled node dropped). For each score: the counts and attainable
range, Fisher's exact test, 1,000 label shuffles and the node jackknife (homophily.stats). BH
q-values run over the 72 label-shuffle p-values (and, separately, the 72 Fisher p-values), then
each score gets its verdict.

Dyadic scores: the same at size 2, where every pair of nodes in some labelled edge is a candidate,
so the score is the dyadic score. The 12 form their own BH family.

Calibration: the five datasets with the fewest candidates (cont-village, email-Enron,
cont-hospital, cont-workplace-13, coauth-dblp) each get 25 random relabellings of their real labels.
Each relabelled copy is pure noise on the real structure and goes through the full pipeline at sizes
3-8 with 1,000 label shuffles; the rejection rate is the share of (copy, size) tests with p < 0.05.
The other three contact networks get the same, so that all five contact networks are covered. Each
(dataset, size) also gets its candidate overlap, the dependence that Fisher's test ignores.

Log odds ratio: s^S_k cannot exceed 1/pi (pi the same-class share of the candidates) nor 1/f (f the
filled share). log r is the log of [odds same-class among filled] / [odds same-class among all
candidates], r = [a / (1 - a)] / [pi / (1 - pi)] with a = Fc / F; r has no 1/pi ceiling and
s^S = r / (pi r + 1 - pi). For each of the 72 scores: log r with a node-jackknife 95% interval (a
measure of precision) and its attainable range, which follows from the score range through the
identity (unbounded above when pi >= f, below when s_min = 0). Given the counts, s^S and log r are
monotone functions of the same quantity, so the scale changes the appearance of a score, not the
evidence; the verdicts are the shuffle's, on the score scale.

Seeds: default_rng([20261102, dataset index, k]) for the scores (k = 2 for the dyadic ones) and
default_rng([20261102, 1000 + dataset index, copy]) for the calibration. Units of work are cached in
data/cache/robustness/. Writes results/robustness/: pooled.csv, dyadic.csv, verdict_counts.csv,
calibration.csv, calibration_summary.csv, calibration_by_size.csv, calibration_cells.csv,
calibration_clustering.csv (Spearman of the rates against the overlap) and log_odds.csv.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from homophily import data, scores
from homophily import stats as st

OUT = data.RESULTS / "robustness"
CACHE = data.CACHE / "robustness"
SEED = 20261102
SIZES = range(3, 9)
CALIBRATION = ["cont-village", "email-Enron", "cont-hospital", "cont-workplace-13", "coauth-dblp"]
CALIBRATED = CALIBRATION + [d for d in data.CONTACT if d not in CALIBRATION]
warnings.filterwarnings("ignore")
np.seterr(all="ignore")


def tables(dataset):
    """Candidate tables (node indices, filled flags, class codes) of one dataset for sizes 3-8."""
    labels = data.score_labels(dataset)
    out = {}
    below = data.score_filled(dataset, 2)
    for k in SIZES:
        filled = data.score_filled(dataset, k)
        closed = scores.as_array(scores.closed_sets(scores.as_set(below), k), k)
        out[k] = st.candidate_table(filled, closed, labels)
        below = filled
    return out


def run_pooled(dataset):
    """Every quantity of the six simplicial scores of one dataset."""
    index = data.DATASETS.index(dataset)
    rows = []
    for k, (nodes, is_filled, codes) in tables(dataset).items():
        rng = np.random.default_rng([SEED, index, k])
        rows.append({"dataset": dataset, "m": k, **st.analyse(nodes, is_filled, codes, 1000, rng)})
    return rows


def run_dyadic(dataset):
    """The same at size 2, with every pair of nodes in some labelled edge as a candidate."""
    labels = data.score_labels(dataset)
    ids = np.array(sorted(labels))
    codes = np.unique([labels[i] for i in ids], return_inverse=True)[1]
    edges = np.searchsorted(ids, scores.labelled(data.score_filled(dataset, 2), labels))
    member = np.zeros(len(ids), dtype=bool)
    member[np.unique(edges)] = True
    rng = np.random.default_rng([SEED, data.DATASETS.index(dataset), 2])
    return [{"dataset": dataset, "m": 2, **st.analyse_pairs(edges, member, codes, 1000, rng)}]


def run_calibration(dataset):
    """Label-shuffle and Fisher p-values of 25 pure-noise relabellings of one dataset."""
    index = data.DATASETS.index(dataset)
    t = tables(dataset)
    rows = []
    codes = t[3][2]
    overlap = {k: st.candidate_overlap(nodes) for k, (nodes, _, _) in t.items()}
    for copy in range(25):
        rng = np.random.default_rng([SEED, 1000 + index, copy])
        noise = rng.permutation(codes)
        for k, (nodes, is_filled, _) in t.items():
            r = st.analyse(nodes, is_filled, noise, 1000, rng)
            rows.append({"dataset": dataset, "copy": copy, "m": k, "Nc": r["Nc"], "score": r["score"],
                         "p_perm": r["p_perm"], "p_fisher": r["p_fisher"], "overlap": overlap[k]})
    return rows


def run_log_odds(dataset):
    """log r and its jackknife SE for the six simplicial scores of one dataset."""
    rows = []
    for k, (nodes, is_filled, codes) in tables(dataset).items():
        counts = st.pooled_counts(nodes, is_filled, codes)
        rows.append({"dataset": dataset, "m": k, "log_or": st.pooled_log_odds(*counts),
                     "se_log_or": st.jackknife_se(nodes, is_filled, codes, st.pooled_log_odds)})
    return rows


def with_verdicts(rows):
    """BH q-values over the rows (one family), verdicts, and whether only Fisher's test is significant."""
    rows["q_perm"] = st.bh_qvalues(rows["p_perm"])
    rows["q_fisher"] = st.bh_qvalues(rows["p_fisher"])
    rows["verdict"] = [st.verdict(r) for _, r in rows.iterrows()]
    rows["fisher_only"] = (rows["q_fisher"] < st.ALPHA) & ~(rows["q_perm"] < st.ALPHA)
    return rows


def unit_path(unit):
    """The cache file of one unit."""
    kind, dataset = unit
    return CACHE / f"{kind}_{dataset}.csv"


def run_unit(unit):
    """Run one unit and write its CSV."""
    rows = {"pooled": run_pooled, "dyadic": run_dyadic, "calibration": run_calibration}[unit[0]](unit[1])
    pd.DataFrame(rows).to_csv(unit_path(unit), index=False)
    print(unit_path(unit).name, flush=True)


def calibration(cal):
    """Rejection rates overall, for the contact networks, per dataset and per size; the rates and
    overlap of each (dataset, size); and the Spearman correlation of the rates with the overlap."""
    groups = [("", cal[cal["dataset"].isin(CALIBRATION)]), (" contact", cal[cal["dataset"].isin(data.CONTACT)])]
    groups += [(f" {d}", g) for d, g in cal.groupby("dataset", sort=False)]
    summary, by_size = [], []
    for test, col in (("label_shuffle", "p_perm"), ("fisher", "p_fisher")):
        for name, g in groups:
            p = g[col].dropna()
            summary.append({"test": test + name, "n_tests": len(p), "rejections": int((p < st.ALPHA).sum()),
                            "rejection_rate": (p < st.ALPHA).mean()})
        for name, g in groups[:2] + [(" all", cal)]:
            for k, h in g.groupby("m"):
                p = h[col].dropna()
                by_size.append({"test": test + name, "m": k, "n_tests": len(p), "rejection_rate": (p < st.ALPHA).mean()})
    pd.DataFrame(summary).to_csv(OUT / "calibration_summary.csv", index=False)
    pd.DataFrame(by_size).to_csv(OUT / "calibration_by_size.csv", index=False)
    cells = cal.groupby(["dataset", "m"], sort=False).agg(
        tests=("p_fisher", "count"), shuffle_rate=("p_perm", lambda p: (p.dropna() < st.ALPHA).mean()),
        fisher_rate=("p_fisher", lambda p: (p.dropna() < st.ALPHA).mean()), overlap=("overlap", "first")).reset_index()
    cells.to_csv(OUT / "calibration_cells.csv", index=False)
    clustering = []
    for sizes, c in (("all", cells[cells["tests"] > 0]), ("3", cells[(cells["tests"] > 0) & (cells["m"] == 3)])):
        clustering += [{"rate": r, "sizes": sizes, "cells": len(c), **dict(zip(["spearman", "p"], stats.spearmanr(c["overlap"], c[r])))}
                       for r in ("fisher_rate", "shuffle_rate")]
    pd.DataFrame(clustering).to_csv(OUT / "calibration_clustering.csv", index=False)


def odds_from_score(s, pi):
    """The odds ratio that gives score s at same-class share pi: r = s (1 - pi) / (1 - pi s)."""
    return s * (1 - pi) / (1 - pi * s)


def log_odds(t):
    """The log odds table next to s^S, its range and the verdict (read from pooled.csv)."""
    pooled = pd.read_csv(OUT / "pooled.csv")
    t = pooled[["dataset", "m", "N", "F", "Nc", "Fc", "score", "s_min", "s_max", "verdict"]].merge(t, on=["dataset", "m"])
    pi = t["Nc"] / t["N"]
    t["log_or_lo"] = t["log_or"] - st.Z * t["se_log_or"]
    t["log_or_hi"] = t["log_or"] + st.Z * t["se_log_or"]
    t["log_or_min"] = np.log(odds_from_score(t["s_min"], pi))
    t["log_or_max"] = np.where(pi >= t["F"] / t["N"], np.inf, np.log(odds_from_score(t["s_max"], pi)))
    t["interval_excludes_0"] = (t["log_or_lo"] > 0) | (t["log_or_hi"] < 0)
    return t


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    units = [(kind, d) for kind in ("pooled", "dyadic") for d in data.DATASETS] + [("calibration", d) for d in CALIBRATED]
    big = ["hosp-DAWN", "clicks-trivago", "bills-house", "cont-high-school"]
    todo = sorted([u for u in units if not unit_path(u).exists()], key=lambda u: u[1] not in big)
    print(f"{len(todo)} of {len(units)} units to run", flush=True)
    with Pool(len(units)) as pool:
        pool.map(run_unit, todo, chunksize=1)

    pooled = with_verdicts(pd.concat([pd.read_csv(unit_path(("pooled", d))) for d in data.DATASETS], ignore_index=True))
    pooled.to_csv(OUT / "pooled.csv", index=False)
    dyadic = with_verdicts(pd.concat([pd.read_csv(unit_path(("dyadic", d))) for d in data.DATASETS], ignore_index=True))
    dyadic.to_csv(OUT / "dyadic.csv", index=False)
    counts = pd.crosstab(pooled["m"].astype(str), pooled["verdict"])
    counts.loc["total"] = counts.sum()
    counts = counts.reindex(columns=st.VERDICTS, fill_value=0).reset_index()
    counts.columns.name = None
    counts.to_csv(OUT / "verdict_counts.csv", index=False)

    cal = pd.concat([pd.read_csv(unit_path(("calibration", d))) for d in CALIBRATED], ignore_index=True)
    cal.to_csv(OUT / "calibration.csv", index=False)
    calibration(cal)

    with Pool(len(data.DATASETS)) as pool:
        t = pd.DataFrame([r for rows in pool.map(run_log_odds, data.DATASETS) for r in rows])
    log_odds(t).to_csv(OUT / "log_odds.csv", index=False)
    print(counts.to_string())
    print(pd.read_csv(OUT / "calibration_summary.csv").to_string())
