"""Is the score specific to class? How much of the triangle same-class effect remains at fixed tie strength.

Synthetic validation first (homophily.strength): an SSBM edge layer (n = 750, two classes, rho1 = 2,
average degree 30), 100 graphs, four scenarios sharing each skeleton and its random streams:
- S0 null: strengths 1 + Poisson(2) for every pair, fills depend on the weakest tie only;
- S1 strength-driven: same-class pairs are stronger (Poisson 4 against 1), fills depend on the
  weakest tie only, so s^S_3 > 1 without any same-class effect;
- S2 genuine: as S1 plus a same-class effect gamma = 1 on filling;
- S3 mechanical: S2 plus extra interactions of each filled triangle, which inflate its raw strengths.
alpha is set per scenario on 20 separate calibration graphs so that the mean fill rate is 0.3 (S3
uses S2's alpha). Pass rules, fixed in advance:
- S0: the RBG interval of log OR_MH covers 0 in at least 90% of graphs;
- S1: log r > 0 with a jackknife interval excluding 0, and the RBG interval covers 0, each in at
  least 90% of graphs;
- S2: the RBG interval excludes 0 on the positive side in at least 90% of graphs;
- S3: the mean log OR_MH on external strength is within 0.15 of S2's, and the mean on raw strength
  is below it (raw strength over-attributes the effect).

Real data: the five contact networks, closed triangles of the full event list (8-node cutoff),
strata by the weakest external tie (primary), the mean external tie and the weakest raw tie. The
two external stratifiers are the result; the raw one counts the triangle's own meetings and
over-adjusts, so it is kept in shares_all.csv only as a comparison.

The first planned check used 100 graphs, and S1 reached 88% against the 90% gate. The coverage check
on 1,000 further graphs (S0 and S1, 94% for S1) was added after that miss, because a 90% gate on 100
graphs is itself noisy (about 2.4 points of binomial SE at 94% coverage).

Seeds: default_rng([20261103, 7, namespace, graph, stream]), namespace 0 for the experiment, 1 for
calibration and 2 for the coverage check. Writes results/tie_strength/: synthetic_graphs.csv,
synthetic_summary.csv, synthetic_checks.csv, synthetic_coverage_check.csv, alpha.csv, shares.csv
(primary stratifier), shares_all.csv (all three stratifiers) and strata.csv.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

from multiprocessing import Pool

import numpy as np
import pandas as pd

from homophily import data, scores, stats
from homophily import strength as st

OUT = data.RESULTS / "tie_strength"
SEED = 20261103
N, M, RHO1, DEGREE, FILL = 750, 2, 2, 30, 0.3
GRAPHS, CALIBRATION_GRAPHS, COVERAGE_GRAPHS = 100, 20, 1000


def streams(namespace, graph):
    """The random streams of one graph: skeleton, strengths, fill uniforms, mechanical events."""
    return [np.random.default_rng([SEED, 7, namespace, graph, s]) for s in range(4)]


def calibration_inputs(graph):
    """Weakest raw tie and same-class flag of every closed triangle of one calibration graph, per scenario."""
    rngs = streams(1, graph)
    labels, edges, tri, te = st.skeleton(N, M, RHO1, DEGREE, rngs[0])
    same = (labels[tri] == labels[tri[:, :1]]).all(axis=1)
    out = {}
    for name, (mu_in, mu_out, *_) in st.SCENARIOS.items():
        w = st.base_strength(labels, edges, mu_in, mu_out, streams(1, graph)[1])
        out[name] = (w[te].min(axis=1), same)
    return out


def run_graph(args):
    """All four scenarios on one experimental skeleton."""
    graph, alphas = args
    rngs = streams(0, graph)
    labels, edges, tri, te = st.skeleton(N, M, RHO1, DEGREE, rngs[0])
    rows = []
    for name in st.SCENARIOS:
        w, n3, filled, same = st.synthetic_graph(labels, edges, tri, te, name, alphas[name], streams(0, graph)[1:])
        strat = st.stratifiers(w, n3)
        for s in ("min_external", "min_raw") if st.SCENARIOS[name][4] else ("min_external",):
            e = st.effects(tri, filled, same, strat[s], N)
            rows.append({"graph": graph, "scenario": name, "stratifier": s, "n_closed": len(tri),
                         "fill_fraction": filled.mean(), "sS": same[filled].mean() / same.mean(),
                         **{k: e[k] for k in ("n_strata", "log_r", "log_r_lo", "log_r_hi", "log_or_crude", "log_or_mh", "rbg_se")}})
    return rows


def coverage_graph(args):
    """RBG coverage of 0 for S0 and S1 on one extra graph (the coverage check, namespace 2)."""
    graph, alphas = args
    labels, edges, tri, te = st.skeleton(N, M, RHO1, DEGREE, streams(2, graph)[0])
    rows = []
    for name in ("S0", "S1"):
        w, n3, filled, same = st.synthetic_graph(labels, edges, tri, te, name, alphas[name], streams(2, graph)[1:])
        e = st.effects(tri, filled, same, st.stratifiers(w, n3)["min_external"], N)
        rows.append({"scenario": name, "covers_0": abs(e["log_or_mh"]) <= st.Z * e["rbg_se"], "log_or_mh": e["log_or_mh"]})
    return rows


def summarise(g):
    """Means over graphs and the shares of graphs meeting each interval condition."""
    lo, hi = g["log_or_mh"] - st.Z * g["rbg_se"], g["log_or_mh"] + st.Z * g["rbg_se"]
    return pd.Series({"graphs": len(g), "mean_n_closed": g["n_closed"].mean(), "mean_fill_fraction": g["fill_fraction"].mean(),
                      "mean_log_r": g["log_r"].mean(), "share_log_r_jk_excludes_0_positive": (g["log_r_lo"] > 0).mean(),
                      "mean_log_or_mh": g["log_or_mh"].mean(), "sd_log_or_mh": g["log_or_mh"].std(),
                      "share_rbg_covers_0": ((lo <= 0) & (hi >= 0)).mean(), "share_rbg_excludes_0_positive": (lo > 0).mean()})


def checks(s):
    """The four pass rules, the recovery of S2 on external strength and the S3 mean on raw strength."""
    at = lambda sc, st_, col: s[(s["scenario"] == sc) & (s["stratifier"] == st_)][col].iloc[0]
    s2, ext, raw = at("S2", "min_external", "mean_log_or_mh"), at("S3", "min_external", "mean_log_or_mh"), at("S3", "min_raw", "mean_log_or_mh")
    rows = [{"check": "S0", "value": at("S0", "min_external", "share_rbg_covers_0")},
            {"check": "S1", "value": min(at("S1", "min_external", "share_log_r_jk_excludes_0_positive"), at("S1", "min_external", "share_rbg_covers_0"))},
            {"check": "S2", "value": at("S2", "min_external", "share_rbg_excludes_0_positive")},
            {"check": "S3", "value": abs(ext - s2)}]
    rows[0]["pass"], rows[1]["pass"], rows[2]["pass"] = rows[0]["value"] >= 0.9, rows[1]["value"] >= 0.9, rows[2]["value"] >= 0.9
    rows[3]["pass"] = rows[3]["value"] <= 0.15 and raw < ext
    rows.append({"check": "external_recovery", "value": ext - s2, "pass": np.nan})
    rows.append({"check": "raw_over_attribution", "value": raw, "pass": np.nan})
    rows.append({"check": "all", "value": np.nan, "pass": all(r["pass"] for r in rows[:4]), "n_pass": sum(r["pass"] for r in rows[:4])})
    return pd.DataFrame(rows)


def run_dataset(dataset):
    """Shares and per-stratum tables of one contact network (full event list, 8-node cutoff)."""
    events, _ = data.lp_events(dataset)
    events = [ev for ev in events if len(ev) <= scores.MAX_SIZE]
    labels = data.score_labels(dataset)
    filled, closed = scores.build(events, kmax=3)
    tri = scores.labelled(closed[3], labels)
    nodes, is_filled, codes = stats.candidate_table(filled[3], closed[3], labels)
    same = (codes[nodes] == codes[nodes[:, :1]]).all(axis=1)
    w, n3 = st.triangle_strength(tri, *st.cooccurrence(events))
    rows, strata = [], []
    for name, x in st.stratifiers(w, n3).items():
        e = st.effects(nodes, is_filled, same, x, len(codes))
        rows.append({"dataset": dataset, "stratifier": name, "n_closed": len(tri), "n_filled": int(is_filled.sum()),
                     "sS": same[is_filled].mean() / same.mean(), **e})
        stratum, n_strata = st.decile_strata(x)
        for i in range(n_strata):
            m = stratum == i
            if m.any():
                strata.append({"dataset": dataset, "stratifier": name, "stratum": i, "x_min": x[m].min(), "x_max": x[m].max(),
                               "n_closed": int(m.sum()), "n_filled": int(is_filled[m].sum()),
                               "sS": same[m & is_filled].mean() / same[m].mean()})
    return rows, strata


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(20) as pool:
        inputs = pool.map(calibration_inputs, range(CALIBRATION_GRAPHS))
        alphas = {name: st.calibrate_alpha(FILL, beta, gamma, [i[name] for i in inputs])
                  for name, (_, _, beta, gamma, _) in st.SCENARIOS.items() if name != "S3"}
        alphas["S3"] = alphas["S2"]
        graphs = pd.DataFrame([r for rows in pool.map(run_graph, [(g, alphas) for g in range(GRAPHS)]) for r in rows])
        coverage = pd.DataFrame([r for rows in pool.map(coverage_graph, [(g, alphas) for g in range(COVERAGE_GRAPHS)]) for r in rows])
        real = pool.map(run_dataset, data.CONTACT)
    pd.DataFrame([{"scenario": k, "alpha": v} for k, v in alphas.items()]).to_csv(OUT / "alpha.csv", index=False)
    graphs.to_csv(OUT / "synthetic_graphs.csv", index=False)
    summary = graphs.groupby(["scenario", "stratifier"]).apply(summarise, include_groups=False).reset_index()
    summary.to_csv(OUT / "synthetic_summary.csv", index=False)
    checks(summary).to_csv(OUT / "synthetic_checks.csv", index=False)
    coverage.groupby("scenario").agg(graphs=("covers_0", "size"), share_rbg_covers_0=("covers_0", "mean"),
                                     mean_log_or_mh=("log_or_mh", "mean"), sd_log_or_mh=("log_or_mh", "std")).reset_index().to_csv(
        OUT / "synthetic_coverage_check.csv", index=False)

    shares = pd.DataFrame([r for rows, _ in real for r in rows])
    shares.to_csv(OUT / "shares_all.csv", index=False)
    shares[shares["stratifier"] == "min_external"].to_csv(OUT / "shares.csv", index=False)
    pd.DataFrame([r for _, s in real for r in s]).to_csv(OUT / "strata.csv", index=False)
    print(summary.round(3).to_string())
    print(pd.read_csv(OUT / "synthetic_checks.csv").to_string())
    print(shares[["dataset", "stratifier", "n_strata", "log_or_crude", "log_or_mh", "share_vs_crude", "share_vs_crude_lo", "share_vs_crude_hi"]].round(3).to_string())
