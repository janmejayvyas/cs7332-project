"""The simplicial stochastic block model (SSBM, Section 2.1 and SI) and Propositions 1-2.

Nodes belong to classes, and groups form in order of size:
- each pair of nodes joins with probability p_1 if both share a class, else q_1;
- each closed triangle (all three edges present) fills with p_2 if its nodes share a class, else q_2;
- each closed k-set (all its (k-1)-subsets filled) fills with p_{k-1} or q_{k-1}, and so on.
`p` and `q` follow the paper's indexing: p[0] = p_1 (edges), p[1] = p_2 (triangles), p[2] = p_3.
"""
from itertools import product
from math import comb, prod

import numpy as np
from scipy.optimize import brentq

from . import scores


def class_labels(sizes):
    """Labels 0, 1, ... for consecutive blocks of nodes of the given class sizes."""
    return np.repeat(np.arange(len(sizes)), sizes)


def sample(sizes, p, q, kmax, rng):
    """One SSBM draw up to size kmax: labels, filled[k] (k = 2..kmax) and closed[k] (k = 3..kmax).
    One uniform number is drawn per node pair (row order) and per closed k-set (lexicographic order)."""
    labels = class_labels(sizes)
    i, j = np.triu_indices(len(labels), 1)
    keep = rng.random(len(i)) < np.where(labels[i] == labels[j], p[0], q[0])
    filled = {2: np.column_stack([i[keep], j[keep]])}
    closed = {}
    for k in range(3, kmax + 1):
        c = scores.as_array(scores.closed_sets(scores.as_set(filled[k - 1]), k), k)
        same = (labels[c] == labels[c[:, :1]]).all(axis=1)
        closed[k] = c
        filled[k] = c[rng.random(len(c)) < np.where(same, p[k - 2], q[k - 2])]
    return labels, filled, closed


def draw_scores(labels, filled, closed, k):
    """Counts and scores of one draw at size k: s^S_k, s^H_k with the all-nodes baseline, and h,
    the same-class share of the closed k-sets."""
    c = scores.counts(filled[k], closed[k], dict(enumerate(labels.tolist())))
    a, h = c["Fc"] / c["F"], c["Nc"] / c["N"]
    return c | {"h": h, "sS": a / h, "sH": a / scores.hypergraph_baseline(labels, k)}


def fill_probability(composition, p, q):
    """The probability that a k-set with the given class composition and all its subsets are filled."""
    k = sum(composition)
    out = 1.0
    for size in range(2, k + 1):
        same = sum(comb(c, size) for c in composition)
        out *= p[size - 2] ** same * q[size - 2] ** (comb(k, size) - same)
    return out


def expected_hypergraph_score(k, sizes, p, q):
    """The SI closed form of E[s^H_k] (all-nodes baseline): E[same-class filled] / E[filled] / b^H_k."""
    same = sum(comb(n, k) for n in sizes) * fill_probability((k,), p, q)
    total = 0.0
    for comp in product(range(k + 1), repeat=len(sizes)):
        if sum(comp) == k:
            total += prod(comb(n, c) for n, c in zip(sizes, comp)) * fill_probability(comp, p, q)
    bh = sum(comb(n, k) for n in sizes) / comb(sum(sizes), k)
    return same / total / bh


def expected_simplicial_score(p, q, h):
    """Prop. 2: given the same-class share h of the candidates, E[s^S_k] = p / (p h + q (1 - h)),
    with p = p_{k-1} and q = q_{k-1}. It exceeds 1 exactly when p > q."""
    return p / (p * h + q * (1 - h))


def type2_edge_probability(sizes, q1, p2, q2):
    """Prop. 1 Type II: the within-class edge probability p_1 that makes the closed-form E[s^H_3] = 1."""
    return brentq(lambda p1: expected_hypergraph_score(3, sizes, (p1, p2), (q1, q2)) - 1, 1e-4, q1)
