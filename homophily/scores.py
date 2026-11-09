"""Simplicial complexes and the homophily scores of the paper (Eqs. 1-4).

When a group interacts, every subset of it counts as having interacted (the closure property):
- interactions with more than 8 nodes are dropped, together with all their subsets;
- a k-set is filled if it is a subset of some kept interaction;
- a k-set is closed (a candidate) if all its (k-1)-subsets are filled; filled sets are closed.

k-sets are sorted node tuples, or (m, k) int arrays of them; labels is a dict node -> class code,
and k-sets with an unlabelled node are dropped before any score is computed. With h(S) = 1 when
all nodes of S share a class:
- affinity a_k: the share of filled k-sets with h(S) = 1;
- hypergraph score s^H_k = a_k / b^H_k, with b^H_k = sum_c C(n_c, k) / C(n, k) (Eqs. 1-2);
- simplicial score s^S_k = a_k / b^S_k, with b^S_k the share of closed k-sets with h(S) = 1
  (Eqs. 3-4); at size 2 both are the dyadic score a_2 / b^H_2.
The arithmetic follows the authors' Code/compute_scores.py, so the published numbers are
reproduced exactly.
"""
from collections import defaultdict
from itertools import combinations
from math import comb

import numpy as np

MAX_SIZE = 8


# COMPLEXES

def filled_sets(events, k, max_size=MAX_SIZE):
    """All k-subsets of the interactions with at most max_size nodes."""
    out = set()
    for ev in events:
        if k <= len(ev) <= max_size:
            out.update(combinations(sorted(ev), k))
    return out


def closed_sets(filled_below, k):
    """All k-sets whose (k-1)-subsets are all in filled_below: two filled (k-1)-sets sharing their
    first k-2 nodes are joined, and kept when the other (k-1)-subsets are filled too."""
    by_prefix = defaultdict(list)
    for s in filled_below:
        by_prefix[s[:-1]].append(s[-1])
    out = set()
    for prefix, last in by_prefix.items():
        last.sort()
        for i, x in enumerate(last):
            for y in last[i + 1:]:
                cand = prefix + (x, y)
                if all(cand[:j] + cand[j + 1:] in filled_below for j in range(k - 2)):
                    out.add(cand)
    return out


def as_array(ksets, k):
    """A set of k-tuples as a lexicographically sorted (m, k) int array."""
    return np.array(sorted(ksets), dtype=np.int64).reshape(-1, k)


def as_set(arr):
    """An (m, k) array of k-sets as a set of tuples."""
    return set(map(tuple, arr.tolist()))


def build(events, kmax=MAX_SIZE):
    """Filled k-sets (k = 2..kmax) and closed k-sets (k = 3..kmax) of a list of interactions, as arrays."""
    filled = {k: filled_sets(events, k) for k in range(2, kmax + 1)}
    closed = {k: closed_sets(filled[k - 1], k) for k in range(3, kmax + 1)}
    return ({k: as_array(s, k) for k, s in filled.items()}, {k: as_array(s, k) for k, s in closed.items()})


# SCORES

def class_codes(ksets, labels):
    """The class code of every node of every k-set, -1 where a node has no label."""
    lookup = np.full(max(max(labels), int(ksets.max(initial=0))) + 1, -1, dtype=np.int64)
    lookup[list(labels)] = list(labels.values())
    return lookup[ksets]


def labelled(ksets, labels):
    """The k-sets whose nodes all carry a label."""
    return ksets[(class_codes(ksets, labels) >= 0).all(axis=1)]


def same_class(ksets, labels):
    """h(S) for every k-set: True where all nodes are labelled and share one class."""
    c = class_codes(ksets, labels)
    return (c == c[:, :1]).all(axis=1) & (c[:, 0] >= 0)


def hypergraph_baseline(classes, k):
    """Eq. 1, b^H_k = sum_c C(n_c, k) / C(n, k), from one class code per node of the node set."""
    _, counts = np.unique(np.asarray(classes), return_counts=True)
    return sum(comb(int(c), k) for c in counts) / comb(int(counts.sum()), k)


def homophily_table(filled, closed, labels, baseline="code"):
    """One row of the authors' homophily_results.csv for every size in `filled` (2..K; closed: 3..K):
    a_k, b^S_k, b^H_k, the dyadic score, s^H_k and s^S_k with their logs, in the authors' column order.
    The node set of b^H_k is, with baseline="code", the labelled nodes in some filled k-set (the
    authors' code, behind the published numbers); with "paper", all labelled nodes (Eq. 1)."""
    ks = sorted(filled)
    row = {}
    for k in ks:
        f = labelled(filled[k], labels)
        classes = class_codes(np.unique(f), labels) if baseline == "code" else list(labels.values())
        bh = hypergraph_baseline(classes, k)
        if k == 2:
            row["affinity_2"] = same_class(f, labels).mean()
            row["edge_baseline"] = bh
        else:
            row[f"affinity_{k}"] = same_class(f, labels).mean()
            row[f"simplicial_baseline_{k}"] = same_class(labelled(closed[k], labels), labels).mean()
            row[f"hypergraph_baseline_{k}"] = bh
    row["dyadic_score"] = row["affinity_2"] / row["edge_baseline"]
    row["log_dyadic_score"] = np.log(row["dyadic_score"])
    for k in ks[1:]:
        row[f"simplicial_score_{k}"] = row[f"affinity_{k}"] / row[f"simplicial_baseline_{k}"]
        row[f"hypergraph_score_{k}"] = row[f"affinity_{k}"] / row[f"hypergraph_baseline_{k}"]
        row[f"log_simplicial_score_{k}"] = np.log(row[f"simplicial_score_{k}"])
        row[f"log_hypergraph_score_{k}"] = np.log(row[f"hypergraph_score_{k}"])
    return row


def counts(filled, closed, labels):
    """The counts behind s^S_k: N closed sets, F filled, Nc same-class closed, Fc same-class filled."""
    f, c = labelled(filled, labels), labelled(closed, labels)
    return {"N": len(c), "F": len(f), "Nc": int(same_class(c, labels).sum()), "Fc": int(same_class(f, labels).sum())}


def bounds(N, F, pi):
    """The attainable range of s^S_k with N candidates, F filled and a share pi same-class: with
    f = F / N, [max(0, 1/f - (1 - f) / (f pi)), min(1/f, 1/pi)]; NaN when pi = 0."""
    f = np.float64(F) / N
    if pi == 0:
        return np.nan, np.nan
    return np.maximum(0.0, 1 / f - (1 - f) / (f * pi)), np.minimum(1 / f, 1 / pi)


def odds_ratio(a, pi):
    """r = [a / (1 - a)] / [pi / (1 - pi)]: the odds that a filled set is same-class (a = a_k)
    against the odds for a candidate (pi = b^S_k)."""
    return (a / (1 - a)) / (pi / (1 - pi))


def score_from_odds_ratio(r, pi):
    """The identity s^S_k = r / (pi r + 1 - pi) linking the odds ratio and the simplicial score."""
    return r / (pi * r + 1 - pi)
