"""Simulations in the simplicial stochastic block model (SSBM): Propositions 1-2, and how often each
way of reading a score raises a false alarm, finds a real effect, and covers the true score.

Propositions (two equal classes):
- Prop. 1 Type I: n = 2,000, p1 = 0.05, q1 = 0.01, p2 = q2 = 0.5; 50 draws. Pairwise homophily
  alone pushes s^H_3 far above 1 while s^S_3 stays at 1.
- Prop. 1 Type II: n = 2,000, q1 = 0.03, p2 = 0.3, q2 = 0.15 and p1 solved so that the closed-form
  E[s^H_3] = 1; 400 draws. Triangle homophily is present but s^H_3 misses it.
- Prop. 2, size 3: n = 2,000, q1 = 0.01, q2 = 0.15, p1 / q1 in {0.5, 1, 2, 4}, p2 / q2 in
  {0.25, 0.5, 1, 2, 4}; 50 draws per cell. Size 4: n = 1,000, p1 = 0.15, q1 = 0.1, q2 = q3 = 0.3,
  p2 / q2 and p3 / q3 in {0.5, 1, 2}; 30 draws per cell.
A cell's mean differs from 1 when it is more than 3 standard errors away.

Reading rules, on draws up to size 4 scored at sizes 3 and 4 with 199 label shuffles per draw.
Grid: n = 100 / 300 / 1,000 nodes; K = 2 / 10 equal classes; sparse (1,500 expected closed
triangles, fill rate 0.5) or dense (15,000, fill rate 0.8), the same fill rate for tetrahedra.
- No effect, 500 draws per setting: N0 (no homophily: one edge probability p with
  C(n, 3) p^3 closed triangles expected) and N1 (pairwise homophily only: between-class pairs join
  with q = p (W + B) / (3 W + B) and within-class pairs with min(3 q, 0.95), W and B the numbers of
  within- and between-class pairs). The false-alarm rate of a rule is the share of draws in which
  it signals an effect. Rules: our verdict, the paper's sign rule (score != 1), |score - 1| > 1%
  and > 2%, the label shuffle alone and Fisher's test.
- Planted effect E, targets T = 0.80 ... 1.20, 100 draws each: the N1 edges, then at every size the
  closed sets fill with p = T f if same-class and q = f (1 - T h) / (1 - h) otherwise (clipped to
  [0, 1]), h the drawn same-class share. The true score is p / (p h + q (1 - h)) (Prop. 2), which
  is T unless clipping binds. Power is the share of draws our verdict calls distinguishable, by
  bin of the true score.
- Coverage: the share of draws whose 95% jackknife interval covers the true score, and the mean
  jackknife SE against the actual spread of score - true score, over every draw with a defined
  score (also the no-effect draws, true score 1), and over those that could get a verdict.

Seeds: default_rng([20261102, cell index, draw]) for the propositions and
default_rng([20261102, 8, unit index, draw]) for the rules. Rule draws are cached per unit in
data/cache/simulations/. Writes results/simulations/: ssbm_draws.csv, prop1.csv, prop2_cells.csv,
prop2_summary.csv, false_alarms.csv, false_alarm_means.csv, power.csv, coverage.csv,
coverage_eligible.csv, coverage_summary.csv.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import warnings
from math import comb
from multiprocessing import Pool

import numpy as np
import pandas as pd

from homophily import data, scores, ssbm
from homophily import stats as st

OUT = data.RESULTS / "simulations"
CACHE = data.CACHE / "simulations"
SEED = 20261102
TYPE2_P1 = ssbm.type2_edge_probability([1000, 1000], 0.03, 0.3, 0.15)
DENSITY = {"sparse": (1500, 0.5), "dense": (15000, 0.8)}
GRID = [(n, K, d) for n in (100, 300, 1000) for K in (2, 10) for d in ("sparse", "dense")]
TARGETS = (0.8, 0.9, 0.95, 0.98, 0.99, 1.01, 1.02, 1.05, 1.1, 1.2)
BINS = [(-np.inf, -0.15, "<-15%"), (-0.15, -0.075, "-15..-7.5%"), (-0.075, -0.035, "-7.5..-3.5%"),
        (-0.035, -0.015, "-3.5..-1.5%"), (-0.015, -0.005, "-1.5..-0.5%"), (-0.005, 0.005, "±0.5%"),
        (0.005, 0.015, "0.5..1.5%"), (0.015, 0.035, "1.5..3.5%"), (0.035, 0.075, "3.5..7.5%"),
        (0.075, 0.15, "7.5..15%"), (0.15, np.inf, ">15%")]
RULES = ["ours", "sign", "t1", "t2", "perm_only", "fisher"]
KEEP = ["N", "F", "Nc", "score", "se_jack", "p_perm", "p_fisher", "verdict", "defined"] + RULES
warnings.filterwarnings("ignore")
np.seterr(all="ignore")


# PROPOSITIONS 1 AND 2

def cells():
    """Every cell: (experiment, cell, class sizes, p, q, size k, draws)."""
    out = [("prop1", "type1", [1000, 1000], (0.05, 0.5), (0.01, 0.5), 3, 50),
           ("prop1", "type2", [1000, 1000], (TYPE2_P1, 0.3), (0.03, 0.15), 3, 400)]
    for r1 in (0.5, 1, 2, 4):
        for r2 in (0.25, 0.5, 1, 2, 4):
            out.append(("prop2_k3", f"r1={r1},r2={r2}", [1000, 1000], (0.01 * r1, 0.15 * r2), (0.01, 0.15), 3, 50))
    for r2 in (0.5, 1, 2):
        for r3 in (0.5, 1, 2):
            out.append(("prop2_k4", f"r2={r2},r3={r3}", [500, 500], (0.15, 0.3 * r2, 0.3 * r3), (0.1, 0.3, 0.3), 4, 30))
    return out


def prop_draw(job):
    """One SSBM draw of one cell, scored at its size."""
    index, rep = job
    experiment, cell, sizes, p, q, k, _ = cells()[index]
    rng = np.random.default_rng([SEED, index, rep])
    labels, filled, closed = ssbm.sample(sizes, p, q, k, rng)
    s = ssbm.draw_scores(labels, filled, closed, k)
    return [{"experiment": experiment, "cell": cell, "rep": rep, "k": k, "p": p[k - 2], "q": q[k - 2], **s,
             "expected_sS": ssbm.expected_simplicial_score(p[k - 2], q[k - 2], s["h"])}]


def sign(mean, se):
    """'>1', '<1' or '=1': whether a mean is more than 3 standard errors from 1."""
    return ">1" if mean - 3 * se > 1 else "<1" if mean + 3 * se < 1 else "=1"


def cell_summary(g):
    """Mean, standard deviation and standard error of the scores of one cell."""
    n = len(g)
    return pd.Series({"draws": n, "N_mean": g["N"].mean(), "sS_mean": g["sS"].mean(), "sS_sd": g["sS"].std(),
                      "sS_se": g["sS"].std() / np.sqrt(n), "sH_mean": g["sH"].mean(), "sH_se": g["sH"].std() / np.sqrt(n),
                      "expected_sS_mean": g["expected_sS"].mean(), "p": g["p"].iloc[0], "q": g["q"].iloc[0]})


def propositions():
    """Run every cell and write the draws, Prop. 1 and the Prop. 2 grid."""
    jobs = [(i, rep) for i, cell in enumerate(cells()) for rep in range(cell[6])]
    with Pool(30) as pool:
        draws = pd.DataFrame([row for rows in pool.imap(prop_draw, jobs, chunksize=4) for row in rows])
    draws.to_csv(OUT / "ssbm_draws.csv", index=False)
    summary = draws.groupby(["experiment", "cell", "k"], sort=False).apply(cell_summary, include_groups=False).reset_index()

    prop1 = summary[summary["experiment"] == "prop1"].copy()
    prop1["case"] = prop1["cell"]
    prop1["p1"] = [0.05, TYPE2_P1]
    prop1["sH3_closed_form"] = [ssbm.expected_hypergraph_score(3, [1000, 1000], (0.05, 0.5), (0.01, 0.5)),
                                ssbm.expected_hypergraph_score(3, [1000, 1000], (TYPE2_P1, 0.3), (0.03, 0.15))]
    prop1 = prop1.rename(columns={"sH_mean": "sH3_mean", "sH_se": "sH3_se", "sS_mean": "sS3_mean", "sS_se": "sS3_se"})
    prop1[["case", "p1", "draws", "sH3_mean", "sH3_se", "sH3_closed_form", "sS3_mean", "sS3_se"]].to_csv(OUT / "prop1.csv", index=False)

    prop2 = summary[summary["experiment"].str.startswith("prop2")].copy()
    prop2["predicted"] = np.where(prop2["p"] > prop2["q"], ">1", np.where(prop2["p"] < prop2["q"], "<1", "=1"))
    prop2["observed"] = [sign(m, s) for m, s in zip(prop2["sS_mean"], prop2["sS_se"])]
    prop2["mean_sign_correct"] = np.sign(prop2["sS_mean"] - 1) == np.sign(prop2["p"] - prop2["q"])
    prop2.to_csv(OUT / "prop2_cells.csv", index=False)
    rows = []
    for k, g in prop2.groupby("k"):
        nonnull, null = g[g["predicted"] != "=1"], g[g["predicted"] == "=1"]
        rows.append({"k": k, "nonnull_cells": len(nonnull), "correct_sign": int(nonnull["mean_sign_correct"].sum()),
                     "share_correct_sign": nonnull["mean_sign_correct"].mean(),
                     "nonnull_observed_as_predicted": int((nonnull["observed"] == nonnull["predicted"]).sum()),
                     "null_cells": len(null), "null_within_3se": int((null["observed"] == "=1").sum())})
    pd.DataFrame(rows).to_csv(OUT / "prop2_summary.csv", index=False)


# READING RULES

def edge_probabilities(n, K, density, pairwise):
    """Within- and between-class edge probabilities of one setting (see the module docstring)."""
    p = (DENSITY[density][0] / comb(n, 3)) ** (1 / 3)
    if not pairwise:
        return p, p
    within = K * comb(n // K, 2)
    between = comb(n, 2) - within
    q = p * (within + between) / (3 * within + between)
    return min(3 * q, 0.95), q


def planted_fill(closed, labels, f, target, rng):
    """Fill closed k-sets with p = T f (same-class) or q = f (1 - T h) / (1 - h) (mixed); returns the
    filled sets and the true score p / (p h + q (1 - h))."""
    same = (labels[closed] == labels[closed[:, :1]]).all(axis=1)
    h = same.mean()
    p = min(target * f, 1.0)
    q = min(max(f * (1 - target * h) / (1 - h), 0.0), 1.0)
    return closed[rng.random(len(closed)) < np.where(same, p, q)], ssbm.expected_simplicial_score(p, q, h)


def draw(n, K, density, scenario, target, rng):
    """One draw up to size 4: labels, filled[k], closed[k] and the true score at sizes 3 and 4."""
    sizes = [n // K] * K
    p1, q1 = edge_probabilities(n, K, density, scenario != "N0")
    f = DENSITY[density][1]
    if scenario != "E":
        labels, filled, closed = ssbm.sample(sizes, (p1, f, f), (q1, f, f), 4, rng)
        return labels, filled, closed, {3: 1.0, 4: 1.0}
    labels = ssbm.class_labels(sizes)
    i, j = np.triu_indices(n, 1)
    keep = rng.random(len(i)) < np.where(labels[i] == labels[j], p1, q1)
    filled, closed, true = {2: np.column_stack([i[keep], j[keep]])}, {}, {}
    for k in (3, 4):
        closed[k] = scores.as_array(scores.closed_sets(scores.as_set(filled[k - 1]), k), k)
        filled[k], true[k] = planted_fill(closed[k], labels, f, target, rng)
    return labels, filled, closed, true


def evaluate(labels, filled, closed, k, rng):
    """Every rule on one draw at size k (one test, so q = p)."""
    nodes, is_filled, codes = st.candidate_table(filled[k], closed[k], dict(enumerate(labels.tolist())))
    r = st.analyse(nodes, is_filled, codes, 199, rng)
    r["q_perm"] = r["p_perm"]
    defined = not np.isnan(r["score"])
    r["verdict"] = st.verdict(r)
    r |= {"defined": defined, "ours": r["verdict"] == "distinguishable", "sign": defined and r["score"] != 1,
          "t1": defined and abs(r["score"] - 1) > 0.01, "t2": defined and abs(r["score"] - 1) > 0.02,
          "perm_only": r["p_perm"] < st.ALPHA, "fisher": r["p_fisher"] < st.ALPHA}
    return r


def units():
    """Every unit: (index, scenario, n, K, density, target, draws)."""
    out = [(s, n, K, d, 1.0, 500) for s in ("N0", "N1") for n, K, d in GRID]
    out += [("E", n, K, d, t, 100) for n, K, d in GRID for t in TARGETS]
    return [(i, *u) for i, u in enumerate(out)]


def unit_path(unit):
    """The cache file of one unit."""
    _, scenario, n, K, density, target, _ = unit
    return CACHE / f"{scenario}_n{n}_K{K}_{density}_T{target}.csv"


def run_unit(unit):
    """All draws of one unit, each scored at sizes 3 and 4."""
    index, scenario, n, K, density, target, draws = unit
    rows = []
    for d in range(draws):
        rng = np.random.default_rng([SEED, 8, index, d])
        labels, filled, closed, true = draw(n, K, density, scenario, target, rng)
        for k in (3, 4):
            r = evaluate(labels, filled, closed, k, rng)
            rows.append({"scenario": scenario, "n": n, "K": K, "density": density, "target": target, "draw": d,
                         "k": k, "true": true[k], **{c: r[c] for c in KEEP}})
    pd.DataFrame(rows).to_csv(unit_path(unit), index=False)
    print(unit_path(unit).name, flush=True)


def false_alarms(draws):
    """The false-alarm rate of each rule per scenario and setting (no-effect draws)."""
    g = draws[draws["scenario"] != "E"].groupby(["scenario", "n", "K", "density", "k"], sort=False)
    out = g.agg(draws=("draw", "size"), defined=("defined", "mean"), N=("N", "median"), Nc=("Nc", "median"),
                **{r: (r, "mean") for r in RULES}).reset_index()
    out["mc_se"] = np.sqrt(0.05 * 0.95 / out["draws"])
    out["ours_within_5pct"] = out["ours"] <= 0.05 + 2 * out["mc_se"]
    return out


def power(draws):
    """The power of our verdict by bin of the true score (planted-effect draws)."""
    e = draws[(draws["scenario"] == "E") & draws["true"].notna()].copy()
    e["true_bin"] = [next(label for lo, hi, label in BINS if lo <= t - 1 < hi) for t in e["true"]]
    order = {label: i for i, (_, _, label) in enumerate(BINS)}
    out = e.groupby(["n", "K", "density", "k", "true_bin"]).agg(draws=("draw", "size"), power=("ours", "mean")).reset_index()
    out["order"] = out["true_bin"].map(order)
    return out.sort_values(["n", "K", "density", "k", "order"]).drop(columns="order")


def coverage(draws, eligible):
    """Bias, spread of score - true, mean jackknife SE, coverage and their ratio, over the draws with a
    defined score, or (eligible) only those with at least 5 same-class and 10 unfilled candidates."""
    d = draws[draws["score"].notna()].copy()
    if eligible:
        d = d[(d["Nc"] >= st.MIN_SAME) & (d["N"] - d["F"] >= st.MIN_UNFILLED)]
    d["err"] = d["score"] - d["true"]
    d["covered"] = d["err"].abs() <= 1.96 * d["se_jack"]
    out = d.groupby(["n", "K", "density", "k", "scenario", "target"], sort=False).agg(
        draws=("draw", "size"), bias=("err", "mean"), sd_err=("err", "std"), mean_se=("se_jack", "mean"),
        coverage=("covered", "mean"), N=("N", "median")).reset_index()
    out["se_ratio"] = out["mean_se"] / out["sd_err"]
    out["coverage_ok"] = out["coverage"] >= 0.93
    out["se_ratio_ok"] = out["se_ratio"].between(0.9, 1.3)
    return out


def coverage_summary(tables):
    """Per version: rows, median and IQR of the SE ratio (rows with a defined ratio), its largest
    value over the no-effect rows, and the median coverage."""
    rows = []
    for version, t in tables.items():
        ratio = t["se_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
        null = ratio[t["scenario"] != "E"]
        values = {"rows": len(t), "rows_with_ratio": len(ratio), "se_ratio_median": ratio.median(),
                  "se_ratio_q25": ratio.quantile(0.25), "se_ratio_q75": ratio.quantile(0.75),
                  "se_ratio_max_null": null.max(), "coverage_median": t["coverage"].median(),
                  "rows_coverage_below_0.93": int((t["coverage"] < 0.93).sum())}
        rows += [{"version": version, "statistic": s, "value": v} for s, v in values.items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    propositions()

    todo = [u for u in units() if not unit_path(u).exists()]
    todo.sort(key=lambda u: -(u[6] * (u[2] if u[4] == "dense" else 1)))
    print(f"reading rules: {len(todo)} of {len(units())} units to run", flush=True)
    with Pool(30) as pool:
        pool.map(run_unit, todo, chunksize=1)
    draws = pd.concat([pd.read_csv(unit_path(u)) for u in units()], ignore_index=True)
    fa = false_alarms(draws)
    fa.to_csv(OUT / "false_alarms.csv", index=False)
    pd.DataFrame([{"rule": r, "rate": fa[r].mean(), "max_rate": fa[r].max()} for r in RULES]).to_csv(
        OUT / "false_alarm_means.csv", index=False)
    power(draws).to_csv(OUT / "power.csv", index=False)
    cov = {"primary": coverage(draws, False), "eligible": coverage(draws, True)}
    cov["primary"].to_csv(OUT / "coverage.csv", index=False)
    cov["eligible"].to_csv(OUT / "coverage_eligible.csv", index=False)
    coverage_summary(cov).to_csv(OUT / "coverage_summary.csv", index=False)
    print(pd.read_csv(OUT / "prop1.csv").to_string())
    print(pd.read_csv(OUT / "false_alarm_means.csv").to_string())
    print(pd.read_csv(OUT / "coverage_summary.csv").to_string())
