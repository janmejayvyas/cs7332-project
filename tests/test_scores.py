"""Closed sets, the scores of Eqs. 1-4 on a toy complex, the attainable range and the odds-ratio identity."""
from itertools import combinations
from math import comb

import numpy as np

from homophily import scores


def test_closed_sets_match_brute_force():
    """The prefix join finds exactly the k-sets whose (k-1)-subsets are all filled; filled sets are closed."""
    rng = np.random.default_rng(1)
    events = [tuple(rng.choice(12, size=rng.integers(2, 5), replace=False)) for _ in range(40)]
    for k in range(3, 6):
        below = scores.filled_sets(events, k - 1)
        brute = {s for s in combinations(range(12), k) if all(t in below for t in combinations(s, k - 1))}
        assert scores.closed_sets(below, k) == brute
        assert scores.filled_sets(events, k) <= brute


def test_large_interactions_are_dropped():
    """Interactions with more than 8 nodes are dropped with all their subsets."""
    events = [(1, 2, 3), tuple(range(10, 19)), (3, 2)]
    assert scores.filled_sets(events, 2) == {(1, 2), (1, 3), (2, 3)}
    assert scores.filled_sets(events, 3) == {(1, 2, 3)}


def test_scores_on_a_toy_complex():
    """a_k, b^S_k, b^H_k and the scores on a complex small enough to count by hand."""
    labels = {1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
    filled, closed = scores.build([(1, 2, 3), (3, 4), (2, 4), (4, 5), (3, 5)], kmax=3)
    # closed triangles: (1, 2, 3) filled, (2, 3, 4) and (3, 4, 5) hollow
    assert closed[3].tolist() == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    row = scores.homophily_table(filled, closed, labels)
    assert row["affinity_3"] == 1.0 and row["simplicial_baseline_3"] == 1 / 3 and row["simplicial_score_3"] == 3.0
    # the authors' code baseline uses the nodes of filled triangles (all class 0); the paper's all five
    assert row["hypergraph_baseline_3"] == 1.0
    assert scores.homophily_table(filled, closed, labels, baseline="paper")["hypergraph_baseline_3"] == comb(3, 3) / comb(5, 3)
    # pairs (1,2), (1,3), (2,3), (4,5) are same-class, of 7 edges
    assert row["affinity_2"] == 4 / 7 and row["edge_baseline"] == (comb(3, 2) + comb(2, 2)) / comb(5, 2)
    # k-sets with an unlabelled node are dropped
    assert scores.labelled(np.array([[1, 2], [1, 9]]), labels).tolist() == [[1, 2]]


def test_bounds_contain_the_score_and_are_attained():
    """Filling only same-class or only mixed candidates gives the two ends of the attainable range."""
    N, F, Nc = 100, 30, 20
    lo, hi = scores.bounds(N, F, Nc / N)
    assert np.isclose(hi, (min(F, Nc) / F) / (Nc / N))
    assert np.isclose(lo, (max(0, F - (N - Nc)) / F) / (Nc / N))
    assert lo <= 1 <= hi


def test_odds_ratio_identity():
    """s^S = r / (pi r + 1 - pi) for the odds ratio r."""
    a, pi = 0.4, 0.25
    assert np.isclose(scores.score_from_odds_ratio(scores.odds_ratio(a, pi), pi), a / pi)
