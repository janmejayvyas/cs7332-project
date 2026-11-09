"""Are the scores stable? Time windows and the 8-node cutoff on interaction size.

Both rebuild the complexes from the timestamped interactions (LinkPredictionData) of the 10
timestamped datasets. Labels are the score labels, except for the bills, whose timestamped files use
raw member ids: their link-prediction labels are restricted to the two parties (codes 100, 200).

Source check: the full-period rebuild (interactions with at most 8 nodes) against the ScoreData
filled sets at sizes 2-5: "exact" if the labelled filled k-sets are equal set for set, "approx" if
all counts are within 2%, else "different-source". Only exact datasets count as evidence:
the five contact networks, hosp-DAWN and email-Enron. coauth-dblp is a different source and is
left out of the windows and the cutoff.

Time windows:
- disjoint windows: the kept interactions with a labelled node are split into 4 windows of equal
  event count; each is scored at sizes 3-5, and a score is stable when at least 3 of the 4 windows
  lie on the same side of 1 as the full-data score;
- growing windows [Q(0), Q(c)) and decile slices [Q(c - 0.1), Q(c)), c = 10%..100%, cut at the
  deciles Q of all event times (Q(0) = min - 1, Q(1) = max + 1); windows of one type with the same
  kept events are merged into the first. s^S_3 per window, and its change relative to the first
  window split into the affinity part (log a_3) and the baseline part (log b^S_3).

Cutoff: complexes with cutoffs of 8, 10, 12 nodes and none, scored at sizes 3-5 with the verdict
framework of the robustness analysis and its label shuffles (default_rng([20261102, dataset index,
k])), so cutoff 8 reproduces the main verdicts exactly. For each cutoff, BH runs over the 72-score
family of the robustness analysis with the exact-source rows replaced by that cutoff's; rows that
are infeasible leave the family. The bills keep their main rows (their rebuild differs from
ScoreData at every cutoff) and their cutoff rows get no verdict. A size is computed only if its
filled sets need at most 250 million subsets of the distinct interactions; without a cutoff the
school networks have interactions of up to 136 nodes, so some sizes are infeasible.

Units of work are cached in data/cache/stability/. Writes results/stability/: source_check.csv,
disjoint_windows.csv, disjoint_summary.csv, growing_windows.csv, growing_trends.csv,
cutoff_scores.csv, cutoff_family.csv, cutoff_changes.csv (rows whose verdict differs from the main
analysis), cutoff_summary.csv and cutoff_checks.csv.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

from math import comb, inf
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from homophily import data, scores
from homophily import stats as st

OUT = data.RESULTS / "stability"
CACHE = data.CACHE / "stability"
SEED = 20261102
CUTOFFS = {"8": 8, "10": 10, "12": 12, "none": inf}
CUTOFF_DATASETS = [d for d in data.LP_DATASETS if d != "coauth-dblp"]
LIMIT = 250_000_000
COLUMNS = ["dataset", "m", "N", "F", "Nc", "Fc", "unfilled_total", "score", "s_min", "s_max", "null_mean", "p_perm", "jack_lo", "jack_hi"]
EQUAL_MAIN = ["N", "F", "Nc", "Fc", "score", "null_mean", "null_sd", "null_draws", "p_perm", "se_jack"]


def labels(dataset):
    """The labels for the rebuilt complexes (see the module docstring)."""
    if dataset.startswith("bills-"):
        return {v: c for v, c in data.lp_labels(dataset).items() if c in (100, 200)}
    return data.score_labels(dataset)


def window_counts(events, labels_, k):
    """N, F, Nc, Fc of size k for the interactions of one window."""
    closed = scores.as_array(scores.closed_sets(scores.filled_sets(events, k - 1), k), k)
    return scores.counts(scores.as_array(scores.filled_sets(events, k), k), closed, labels_)


# TIME WINDOWS

def source_check(events, labels_, dataset):
    """The labelled filled k-sets of the full-period rebuild against ScoreData's, k = 2..5."""
    row = {"dataset": dataset}
    rel, equal = [], True
    for k in range(2, 6):
        ours = scores.as_set(scores.labelled(scores.as_array(scores.filled_sets(events, k), k), labels_))
        theirs = scores.as_set(data.score_filled(dataset, k))
        row |= {f"rebuilt_{k}": len(ours), f"scoredata_{k}": len(theirs)}
        rel.append(abs(len(ours) - len(theirs)) / len(theirs))
        equal &= ours == theirs
    row["max_rel_diff"] = max(rel)
    row["sets_equal"] = equal
    row["status"] = "exact" if equal else "approx" if max(rel) <= 0.02 else "different-source"
    return row


def disjoint_windows(times):
    """Window 0..3 of each event: 4 windows of equal event count, split at the time quantiles."""
    edges = np.quantile(times, np.linspace(0, 1, 5))
    return np.clip(np.searchsorted(edges, times, side="right") - 1, 0, 3)


def growing_plan(events, times):
    """Growing windows and decile slices as [type, c, start, end, merged], c in percent."""
    q = np.concatenate([[np.min(times) - 1], np.quantile(times, np.arange(1, 10) / 10), [np.max(times) + 1]])
    small = np.array([len(ev) <= scores.MAX_SIZE for ev in events])
    out = []
    for kind in ("cumulative", "slice"):
        seen = {}
        for c in range(1, 11):
            start = q[0] if kind == "cumulative" else q[c - 1]
            key = np.flatnonzero(small & (times >= start) & (times < q[c])).tobytes()
            if key in seen:
                seen[key][4].append(10 * c)
                continue
            seen[key] = [kind, 10 * c, start, q[c], []]
            out.append(seen[key])
    return out


def run_windows(dataset):
    """Source check, disjoint windows and growing windows of one dataset, written to the cache."""
    events, times = data.lp_events(dataset)
    lab = labels(dataset)
    kept = [(ev, t) for ev, t in zip(events, times) if len(ev) <= scores.MAX_SIZE and any(v in lab for v in ev)]
    rows = [{"part": "source", **source_check([ev for ev, _ in kept], lab, dataset)}]
    if dataset != "coauth-dblp":
        w = disjoint_windows(np.array([t for _, t in kept]))
        for i in range(4):
            evs = [ev for (ev, _), j in zip(kept, w) if j == i]
            for k in (3, 4, 5):
                c = window_counts(evs, lab, k)
                rows.append({"part": "disjoint", "dataset": dataset, "window": i, "m": k, **c,
                             "score": np.float64(c["Fc"]) / c["F"] / (np.float64(c["Nc"]) / c["N"])})
        for kind, c, start, end, merged in growing_plan(events, times):
            evs = [ev for ev, t in zip(events, times) if start <= t < end and len(ev) <= scores.MAX_SIZE]
            n = window_counts(evs, lab, 3)
            rows.append({"part": "growing", "dataset": dataset, "type": kind, "c": c,
                         "merged": ";".join(map(str, merged)), "start": start, "end": end, "n_events_kept": len(evs),
                         "n_filled": n["F"], "n_closed": n["N"], "a3": n["Fc"] / n["F"], "pi": n["Nc"] / n["N"]})
    pd.DataFrame(rows).to_csv(CACHE / f"windows_{dataset}.csv", index=False)
    print(f"{dataset} windows", flush=True)


def disjoint_summary(w, full):
    """Per dataset and size: the full-data score, the windows with a score, how many lie on the same
    side of 1, and the smallest, median and largest window score."""
    rows = []
    for (d, k), g in w.groupby(["dataset", "m"], sort=False):
        s = g["score"].dropna()
        score = full.loc[(d, k), "score"]
        rows.append({"dataset": d, "m": k, "full_score": score, "n_windows": len(s),
                     "same_side": int((np.sign(s - 1) == np.sign(score - 1)).sum()),
                     "win_min": s.min(), "win_median": s.median(), "win_max": s.max()})
    out = pd.DataFrame(rows)
    out["stable"] = out["same_side"] >= 3
    return out


def growing_trends(g):
    """Per dataset: Spearman of log s^S_3 with the window index for growing windows and slices, and
    log s^S_3(100%) - log s^S_3(20%) of the growing windows (the 20% window is the last one starting
    at c <= 20, since a window with the same events is merged into an earlier one)."""
    rows = []
    for d, w in g.groupby("dataset", sort=False):
        row = {"dataset": d}
        for kind in ("cumulative", "slice"):
            x = w[w["type"] == kind]
            row[f"{kind}_windows"] = len(x)
            row[f"{kind}_spearman"] = stats.spearmanr(np.arange(len(x)), x["log_sS3"]).statistic
        cum = w[w["type"] == "cumulative"]
        row["log_sS3_100"] = cum["log_sS3"].iloc[-1]
        row["log_sS3_20"] = cum[cum["c"] <= 20]["log_sS3"].iloc[-1]
        row["endpoint_diff"] = row["log_sS3_100"] - row["log_sS3_20"]
        rows.append(row)
    return pd.DataFrame(rows)


def windows():
    """Run the window units and write the window tables."""
    todo = [d for d in data.LP_DATASETS if not (CACHE / f"windows_{d}.csv").exists()]
    print(f"windows: {len(todo)} of {len(data.LP_DATASETS)} units to run", flush=True)
    with Pool(len(todo) or 1) as pool:
        pool.map(run_windows, todo, chunksize=1)
    rows = pd.concat([pd.read_csv(CACHE / f"windows_{d}.csv") for d in data.LP_DATASETS], ignore_index=True)
    source = rows[rows["part"] == "source"].dropna(axis=1, how="all").drop(columns="part")
    source.to_csv(OUT / "source_check.csv", index=False)
    status = source.set_index("dataset")["status"]

    w = rows[rows["part"] == "disjoint"][["dataset", "window", "m", "N", "F", "Nc", "Fc", "score"]]
    w.insert(1, "source_check", w["dataset"].map(status))
    w.to_csv(OUT / "disjoint_windows.csv", index=False)
    full = pd.read_csv(data.RESULTS / "replication" / "counts.csv").rename(columns={"k": "m"}).set_index(["dataset", "m"])
    summary = disjoint_summary(w, full)
    summary.insert(1, "source_check", summary["dataset"].map(status))
    summary.to_csv(OUT / "disjoint_summary.csv", index=False)

    g = rows[rows["part"] == "growing"][["dataset", "type", "c", "merged", "start", "end", "n_events_kept",
                                         "n_filled", "n_closed", "a3", "pi"]].copy()
    g["sS3"] = g["a3"] / g["pi"]
    g["log_sS3"] = np.log(g["sS3"])
    for col, base in (("dlog_sS3", "log_sS3"), ("dlog_a3", "a3"), ("dlog_pi", "pi")):
        v = g[base] if base == "log_sS3" else np.log(g[base])
        g[col] = v - v.groupby([g["dataset"], g["type"]]).transform("first")
    g.insert(1, "source_check", g["dataset"].map(status))
    g.to_csv(OUT / "growing_windows.csv", index=False)
    trends = growing_trends(g)
    trends.insert(1, "source_check", trends["dataset"].map(status))
    trends.to_csv(OUT / "growing_trends.csv", index=False)


# CUTOFF

def headroom(rows):
    """The distance from 1 to the attainable bound in the direction each score deviates."""
    return (rows["s_max"] - 1).where(rows["score"] >= 1, 1 - rows["s_min"])


def run_cutoff(unit):
    """Counts and verdict quantities of one dataset at one cutoff, sizes 3-5."""
    dataset, cutoff = unit
    lab = labels(dataset)
    events = {tuple(sorted(set(ev))) for ev in data.lp_events(dataset)[0] if len(set(ev)) <= CUTOFFS[cutoff]}
    lengths = np.array([len(ev) for ev in events])
    rows = []
    below = scores.filled_sets(events, 2, inf)
    for k in (3, 4, 5):
        work = sum(comb(int(n), k) for n in lengths)
        row = {"dataset": dataset, "cutoff": cutoff, "m": k, "subsets": work, "feasible": work <= LIMIT}
        if not row["feasible"]:
            rows += [row | {"m": j, "subsets": sum(comb(int(n), j) for n in lengths), "feasible": False} for j in (3, 4, 5) if j >= k]
            break
        filled = scores.filled_sets(events, k, inf)
        closed = scores.as_array(scores.closed_sets(below, k), k)
        nodes, is_filled, codes = st.candidate_table(scores.as_array(filled, k), closed, lab)
        rng = np.random.default_rng([SEED, data.DATASETS.index(dataset), k])
        rows.append(row | st.analyse(nodes, is_filled, codes, 1000, rng))
        below = filled
    pd.DataFrame(rows).to_csv(CACHE / f"cutoff_{dataset}_{cutoff}.csv", index=False)
    print(f"{dataset} cutoff {cutoff}", flush=True)


def cutoff():
    """Run the cutoff units and write the cutoff tables."""
    units = [(d, c) for d in CUTOFF_DATASETS for c in CUTOFFS]
    todo = [u for u in units if not (CACHE / f"cutoff_{u[0]}_{u[1]}.csv").exists()]
    todo.sort(key=lambda u: (u[1] != "none", u[0] not in ("hosp-DAWN", "cont-high-school", "cont-primary-school")))
    print(f"cutoff: {len(todo)} of {len(units)} units to run", flush=True)
    with Pool(12) as pool:
        pool.map(run_cutoff, todo, chunksize=1)

    rows = pd.concat([pd.read_csv(CACHE / f"cutoff_{d}_{c}.csv", dtype={"cutoff": str}) for d, c in units], ignore_index=True)
    status = pd.read_csv(OUT / "source_check.csv").set_index("dataset")["status"]
    rows.insert(1, "source_check", rows["dataset"].map(status))
    pooled = pd.read_csv(data.RESULTS / "robustness" / "pooled.csv")
    pooled["headroom"] = headroom(pooled)
    family = []
    for c in CUTOFFS:
        mine = rows[(rows["cutoff"] == c) & (rows["source_check"] == "exact")]
        keep = pooled[~pooled.set_index(["dataset", "m"]).index.isin(mine.set_index(["dataset", "m"]).index)]
        fam = pd.concat([keep[COLUMNS].assign(rows_from="main"), mine[mine["feasible"]][COLUMNS].assign(rows_from=f"cutoff {c}")])
        fam.insert(0, "cutoff", c)
        fam["q_perm"] = st.bh_qvalues(fam["p_perm"])
        fam["verdict"] = [st.verdict(r) for _, r in fam.iterrows()]
        family.append(fam)
    family = pd.concat(family, ignore_index=True)
    family["headroom"] = headroom(family)
    family["excludes_null"] = (family["jack_lo"] > family["null_mean"]) | (family["jack_hi"] < family["null_mean"])
    family = family.merge(pooled[["dataset", "m", "score", "q_perm", "headroom", "verdict"]].rename(
        columns={"score": "score_main", "q_perm": "q_main", "headroom": "headroom_main", "verdict": "verdict_main"}), on=["dataset", "m"])
    family.to_csv(OUT / "cutoff_family.csv", index=False)
    family[family["verdict"] != family["verdict_main"]].to_csv(OUT / "cutoff_changes.csv", index=False)

    rows = rows.merge(family[["cutoff", "dataset", "m", "q_perm", "verdict"]], on=["cutoff", "dataset", "m"], how="left")
    rows.loc[~rows["feasible"], "verdict"] = "infeasible"
    rows.loc[rows["source_check"] != "exact", "verdict"] = "approx source"
    rows.to_csv(OUT / "cutoff_scores.csv", index=False)
    wide = rows.pivot(index=["dataset", "source_check", "m"], columns="cutoff", values=["score", "verdict"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide.reset_index().to_csv(OUT / "cutoff_summary.csv", index=False)

    # Cutoff 8 must give the main counts (replication) and verdict quantities (robustness) on the
    # exact-source datasets; q-values are compared to 1e-12, the precision of a CSV read.
    main = pd.read_csv(data.RESULTS / "replication" / "counts.csv").rename(columns={"k": "m"})
    c8 = rows[(rows["cutoff"] == "8") & (rows["source_check"] == "exact")]
    counts = c8.merge(main, on=["dataset", "m"], suffixes=("", "_main"))
    counts = (counts[["N", "F", "Nc", "Fc", "score"]].to_numpy() == counts[["N_main", "F_main", "Nc_main", "Fc_main", "score_main"]].to_numpy()).all(axis=1)
    same = c8.merge(pooled, on=["dataset", "m"], suffixes=("", "_main"))
    same = (same[EQUAL_MAIN].to_numpy() == same[[f"{c}_main" for c in EQUAL_MAIN]].to_numpy()).all(axis=1)
    f8 = family[family["cutoff"] == "8"]
    checks = [{"check": "cutoff8_counts_equal_replication", "value": int(counts.sum()), "of": len(counts)},
              {"check": "cutoff8_rows_equal_robustness", "value": int(same.sum()), "of": len(same)},
              {"check": "cutoff8_family_equals_robustness", "of": len(f8),
               "value": int(((f8["verdict"] == f8["verdict_main"]) & np.isclose(f8["q_perm"], f8["q_main"], rtol=1e-12, atol=0, equal_nan=True)).sum())}]
    checks += [{"check": f"family_tests_cutoff_{c}", "value": int(g["p_perm"].notna().sum()), "of": len(g)} for c, g in family.groupby("cutoff", sort=False)]
    pd.DataFrame(checks).to_csv(OUT / "cutoff_checks.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    windows()
    cutoff()
    print(pd.read_csv(OUT / "disjoint_summary.csv").round(3).to_string())
    print(pd.read_csv(OUT / "growing_trends.csv").round(3).to_string())
    print(pd.read_csv(OUT / "cutoff_summary.csv").round(3).to_string())
    print(pd.read_csv(OUT / "cutoff_checks.csv").to_string())
