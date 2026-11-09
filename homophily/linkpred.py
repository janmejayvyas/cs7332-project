"""The authors' link-prediction task (Section 3, Fig. 6): candidates, features and logistic regression.

Follows Code/link_prediction.py of the PNAS repository:
- cutoffs are quantiles of all raw event times: t0 = min - 1, q25, q50, t1 = max + 1;
- fit stage: history [t0, q25), outcomes [q25, q50); test stage: history [t0, q50), outcomes [q50, t1);
- only interactions with at most 8 nodes are used;
- candidates are the closed-but-not-filled k-sets of the history, in lexicographic order; a
  candidate is positive if it is a subset of some outcome interaction;
- 2 (2 C(k,2) + 2k + 1) structural features (26 for k = 3), plus a same-class indicator in the
  "homophily feature" model;
- a StandardScaler fitted on the fit stage, then logistic regression (liblinear, C = 1e42);
- the score is the relative AUC-PR: average precision divided by the share of positives.
"""
from itertools import combinations
from math import comb

import numpy as np
from scipy.sparse import coo_array, csr_array
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from . import scores


def cutoffs(times):
    """The task's four time points: min - 1, the 25% and 50% quantiles of all event times, max + 1."""
    return np.min(times) - 1, np.quantile(times, 0.25), np.quantile(times, 0.5), np.max(times) + 1


def window(events, times, start, end):
    """Interactions with at most 8 nodes and start <= t < end."""
    return [ev for ev, t in zip(events, times) if start <= t < end and len(ev) <= scores.MAX_SIZE]


def history(events):
    """Pair weights, neighbour sets and node strengths of a history window (process_aux in the authors' code).

    B[i, j] is the number of interactions containing both i and j (the diagonal is left out).
    The strength of a node is its row sum of B.
    """
    rows = np.array([v for ev in events for v in ev], dtype=np.int64)
    cols = np.repeat(np.arange(len(events)), [len(ev) for ev in events])
    A = coo_array((np.ones(len(rows)), (rows, cols))).tocsr()
    B = (A @ A.T).tocoo()
    off = B.row != B.col
    B = csr_array((B.data[off], (B.row[off], B.col[off])), shape=B.shape)
    nbrs = [frozenset(B.indices[B.indptr[i]:B.indptr[i + 1]].tolist()) for i in range(B.shape[0])]
    return {"B": B, "nbrs": nbrs, "strength": np.asarray(B.sum(axis=1)).ravel()}


def lookup(M, i, j):
    """The entries M[i, j] of a sparse matrix for arrays of row and column indices."""
    M = M.tocoo()
    n = M.shape[1]
    keys = M.row.astype(np.int64) * n + M.col
    order = np.argsort(keys)
    keys, vals = keys[order], M.data[order]
    q = i.astype(np.int64) * n + j
    pos = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[pos] == q, vals[pos], 0)


def pairs(k):
    """The order of node pairs in the authors' features: (1,2), (2,3), (1,3) for k = 3, lexicographic otherwise."""
    if k == 3:
        return [(0, 1), (1, 2), (0, 2)]
    return list(combinations(range(k), 2))


def candidates(hist_events, k):
    """Closed-but-not-filled k-sets of the history window, in lexicographic order (get_hollow_size_k)."""
    closed = scores.closed_sets(scores.filled_sets(hist_events, k - 1), k)
    return scores.as_array(closed - scores.filled_sets(hist_events, k), k)


def outcomes(cands, outcome_events, k):
    """1 for each candidate that is a subset of some outcome interaction, else 0 (get_closures_k)."""
    target = scores.filled_sets(outcome_events, k)
    return np.array([c in target for c in map(tuple, cands.tolist())], dtype=np.int64)


def features(cands, hist, k):
    """The authors' structural features of each candidate k-set (create_feature_matrix).

    For the node pairs in `pairs(k)`: pair weights B[i, j]; for each node: degree and strength;
    for each pair: common neighbours; then the common neighbours of all k nodes. These are followed
    by the logs of the weights, degrees and strengths and log(1 + x) of the common-neighbour counts.

    Self-loop artifact, reproduced on purpose: the authors set the diagonal of B to an explicit zero
    and networkx turns every stored zero into a self-loop. Degrees therefore count 2 more, each pair's
    common neighbours include the two nodes themselves (+2), and the common neighbours of all k
    nodes include the k nodes themselves (+k).
    """
    P = pairs(k)
    B, nbrs = hist["B"], hist["nbrs"]
    adj = csr_array((np.ones(B.nnz), B.indices, B.indptr), shape=B.shape)
    common = adj @ adj
    degree = np.array([len(s) for s in nbrs]) + 2
    weight = [lookup(B, cands[:, a], cands[:, b]) for a, b in P]
    pair_common = [lookup(common, cands[:, a], cands[:, b]) + 2 for a, b in P]
    all_common = [len(frozenset.intersection(*[nbrs[v] for v in c])) + k for c in cands.tolist()]
    raw = np.column_stack(weight + [degree[cands[:, i]] for i in range(k)] +
                          [hist["strength"][cands[:, i]] for i in range(k)] + pair_common + [all_common]).astype(float)
    m = comb(k, 2) + 2 * k
    return np.hstack([raw, np.log(raw[:, :m]), np.log(raw[:, m:] + 1)])


def same_class_feature(cands, labels):
    """The homophily feature: 1 if all nodes of the candidate are labelled and share one class."""
    return scores.same_class(cands, labels).astype(float)


def fit_predict(X_fit, y_fit, X_test):
    """Scale with the fit stage, fit liblinear logistic regression with C = 1e42 and predict test probabilities."""
    scaler = StandardScaler().fit(X_fit)
    clf = LogisticRegression(solver="liblinear", C=1e42).fit(scaler.transform(X_fit), y_fit)
    return clf.predict_proba(scaler.transform(X_test))[:, 1]


def relative_auc_pr(y, prob):
    """Average precision divided by the share of positives, the y-axis quantity of Fig. 6."""
    return average_precision_score(y, prob) / np.mean(y)
