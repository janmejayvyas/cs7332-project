"""Tie strength: does s^S_3 still show homophily once pairwise tie strength is held fixed?

A triangle may fill because its pairs meet often, not because its members share a class. Closed
triangles (k = 3) are grouped into strata by the strength of their ties, and the same-class effect
on filling is measured within strata with the Mantel-Haenszel odds ratio:
- the strength of a pair is the number of interactions containing both nodes (w_ab); its external
  strength leaves out the interactions that contain the whole triangle: w_ab - n_abc;
- strata are the deciles of the weakest external tie of the triangle (primary), of the mean
  external tie, or of the weakest raw tie, with ties kept together;
- each stratum gives a 2 x 2 table, filled or open (closed, not filled) by same-class or mixed;
- OR_MH = sum(a d / n) / sum(b c / n) over strata, against the crude OR = A D / (B C) of the
  summed table; the share log OR_MH / log OR_crude is the part of the same-class effect left
  after holding tie strength fixed.

The synthetic validation (four scenarios on an SSBM edge layer) checks that the estimate removes
a pure strength effect and keeps a genuine same-class effect.
"""
from math import comb

import numpy as np

from . import scores, ssbm

Z = 1.96
SCENARIOS = {"S0": (2, 2, 1.5, 0.0, False), "S1": (4, 1, 1.5, 0.0, False), "S2": (4, 1, 1.5, 1.0, False),
             "S3": (4, 1, 1.5, 1.0, True)}


# CO-OCCURRENCE COUNTS

def cooccurrence(events):
    """Counts of node pairs and node triples over the interactions: dicts keyed by sorted tuples."""
    pairs, triples = {}, {}
    for ev in events:
        nodes = sorted(set(ev))
        for i, a in enumerate(nodes):
            for j in range(i + 1, len(nodes)):
                key = (a, nodes[j])
                pairs[key] = pairs.get(key, 0) + 1
                for c in nodes[j + 1:]:
                    t = (a, nodes[j], c)
                    triples[t] = triples.get(t, 0) + 1
    return pairs, triples


def triangle_strength(tri, pairs, triples):
    """Raw strengths (w_ab, w_ac, w_bc) of each closed triangle and n_abc, the interactions with all three."""
    w = np.array([[pairs.get((a, b), 0), pairs.get((a, c), 0), pairs.get((b, c), 0)] for a, b, c in tri.tolist()])
    n3 = np.array([triples.get(t, 0) for t in map(tuple, tri.tolist())])
    return w.reshape(-1, 3), n3


def stratifiers(w, n3):
    """The three stratifiers: weakest external tie (primary), mean external tie, weakest raw tie."""
    ext = w - n3[:, None]
    return {"min_external": ext.min(axis=1).astype(float), "mean_external": ext.mean(axis=1),
            "min_raw": w.min(axis=1).astype(float)}


def decile_strata(x):
    """Stratum of each triangle: decile bins of x with ties kept together (cuts at the unique deciles)."""
    cuts = np.unique(np.quantile(x, np.arange(1, 10) / 10))
    return np.searchsorted(cuts, x, side="left"), len(cuts) + 1


# MANTEL-HAENSZEL

def tables(nodes, is_filled, same, stratum, n_strata, n_nodes):
    """2 x 2 tables per stratum as rows (filled same, filled mixed, open same, open mixed), for all
    triangles and, per node, for the triangles that contain it (for the jackknife)."""
    key = stratum * 4 + np.where(is_filled, 0, 2) + np.where(same, 0, 1)
    full = np.bincount(key, minlength=n_strata * 4).reshape(n_strata, 4)
    per = np.bincount((nodes * (n_strata * 4) + key[:, None]).ravel(), minlength=n_nodes * n_strata * 4)
    return full, per.reshape(n_nodes, n_strata, 4)


def mh_log_or(t):
    """log OR_MH over the stratum axis of t[..., stratum, cell]."""
    t = t.astype(np.float64)
    n = t.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(n > 0, t[..., 0] * t[..., 3] / n, 0).sum(-1)
        s = np.where(n > 0, t[..., 1] * t[..., 2] / n, 0).sum(-1)
        return np.log(r / s)


def crude_log_or(t):
    """log of the crude odds ratio A D / (B C) of the tables summed over strata."""
    a, b, c, d = np.moveaxis(t.sum(-2).astype(np.float64), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(a * d / (b * c))


def log_r(t):
    """log r, the odds ratio of the same-class share among filled triangles against all closed ones
    (the identity s^S = r / (pi r + 1 - pi))."""
    a, b, c, d = np.moveaxis(t.sum(-2).astype(np.float64), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        af, pi = a / (a + b), (a + c) / (a + b + c + d)
        return np.log((af / (1 - af)) / (pi / (1 - pi)))


def rbg_se(t):
    """Robins-Breslow-Greenland standard error of log OR_MH for tables t[stratum, cell]."""
    t = t[t.sum(1) > 0].astype(np.float64)
    a, b, c, d = t.T
    n = t.sum(1)
    p, q, r, s = (a + d) / n, (b + c) / n, a * d / n, b * c / n
    R, S = r.sum(), s.sum()
    return np.sqrt((p * r).sum() / (2 * R ** 2) + (p * s + q * r).sum() / (2 * R * S) + (q * s).sum() / (2 * S ** 2))


def jackknife(theta, loo):
    """Node-jackknife SE and 95% interval of theta from its leave-one-node-out values."""
    n = len(loo)
    se = np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())
    return se, theta - Z * se, theta + Z * se


def effects(nodes, is_filled, same, x, n_nodes):
    """For one stratifier: log r, log OR_crude, log OR_MH and the share log OR_MH / log OR_crude, each
    with a node-jackknife interval, plus the RBG SE of log OR_MH and the number of non-empty strata."""
    stratum, n_strata = decile_strata(x)
    full, per = tables(nodes, is_filled, same, stratum, n_strata, n_nodes)
    loo = full[None] - per
    values = {"log_r": (log_r(full), log_r(loo)), "log_or_crude": (crude_log_or(full), crude_log_or(loo)),
              "log_or_mh": (mh_log_or(full), mh_log_or(loo))}
    values["share_vs_crude"] = (values["log_or_mh"][0] / values["log_or_crude"][0], values["log_or_mh"][1] / values["log_or_crude"][1])
    out = {"n_strata": int((full.sum(1) > 0).sum()), "rbg_se": rbg_se(full)}
    for name, (v, vl) in values.items():
        se, lo, hi = jackknife(v, vl)
        out |= {name: v, f"{name}_se": se, f"{name}_lo": lo, f"{name}_hi": hi}
    return out


# SYNTHETIC VALIDATION

def edge_probabilities(n, m, rho1, avg_degree):
    """p1 = rho1 q1 with expected average degree avg_degree, from the exact same-class and mixed pair counts."""
    within = m * comb(n // m, 2)
    across = comb(n, 2) - within
    q1 = avg_degree * n / (2 * (rho1 * within + across))
    return rho1 * q1, q1


def skeleton(n, m, rho1, avg_degree, rng):
    """One SSBM edge layer: labels, edges (i < j, lexicographic), closed triangles and, for each
    triangle, the row indices of its edges ab, ac, bc."""
    p1, q1 = edge_probabilities(n, m, rho1, avg_degree)
    labels, filled, _ = ssbm.sample([n // m] * m, (p1,), (q1,), 2, rng)
    edges = filled[2]
    tri = scores.as_array(scores.closed_sets(scores.as_set(edges), 3), 3)
    keys = edges[:, 0] * n + edges[:, 1]
    a, b, c = tri.T
    te = np.column_stack([np.searchsorted(keys, a * n + b), np.searchsorted(keys, a * n + c), np.searchsorted(keys, b * n + c)])
    return labels, edges, tri, te


def base_strength(labels, edges, mu_in, mu_out, rng):
    """Pair strengths 1 + Poisson(mu_in) for same-class edges and 1 + Poisson(mu_out) for mixed ones."""
    return 1 + rng.poisson(np.where(labels[edges[:, 0]] == labels[edges[:, 1]], mu_in, mu_out))


def fill_probability(alpha, beta, gamma, min_strength, same):
    """sigmoid(alpha + beta log(weakest tie) + gamma same-class): the chance that a closed triangle fills."""
    return 1 / (1 + np.exp(-(alpha + beta * np.log(min_strength) + gamma * same)))


def calibrate_alpha(target, beta, gamma, inputs):
    """alpha such that the mean fill probability over the calibration graphs equals target (bisection)."""
    lo, hi = -30.0, 30.0
    while hi - lo > 1e-10:
        mid = (lo + hi) / 2
        mean = np.mean([fill_probability(mid, beta, gamma, w, s).mean() for w, s in inputs])
        lo, hi = (mid, hi) if mean < target else (lo, mid)
    return (lo + hi) / 2


def synthetic_graph(labels, edges, tri, te, scenario, alpha, rngs):
    """One scenario on one skeleton: raw triangle strengths, n_abc, filled flags and same-class flags.
    S3 adds mechanical events: each filled triangle gets Geometric(1/3) interactions of its three
    nodes (mean 3), counted in n_abc and in the strength of each of its edges."""
    mu_in, mu_out, beta, gamma, mechanical = SCENARIOS[scenario]
    w = base_strength(labels, edges, mu_in, mu_out, rngs[0])
    same = (labels[tri] == labels[tri[:, :1]]).all(axis=1)
    filled = rngs[1].random(len(tri)) < fill_probability(alpha, beta, gamma, w[te].min(axis=1), same)
    n3 = np.zeros(len(tri), dtype=np.int64)
    if mechanical:
        n3[filled] = rngs[2].geometric(1 / 3, filled.sum())
        np.add.at(w, te[filled].ravel(), np.repeat(n3[filled], 3))
    return w[te], n3, filled, same
