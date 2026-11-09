"""The label-shuffle p-value, the node jackknife, BH q-values and the order of the verdict rules."""
import numpy as np

from homophily import scores
from homophily import stats as st


def toy():
    """A small random complex with two classes: its candidate table, filled and closed sets, labels."""
    rng = np.random.default_rng(3)
    events = [tuple(rng.choice(30, size=rng.integers(2, 4), replace=False)) for _ in range(120)]
    filled, closed = scores.build(events, kmax=3)
    labels = {i: int(i % 2) for i in range(30)}
    return st.candidate_table(filled[3], closed[3], labels), filled, closed, labels


def test_counts_give_eq4_and_the_log_odds():
    """The score from the candidate counts equals s^S_3, and exp(log odds) is the odds ratio."""
    (nodes, is_filled, codes), filled, closed, labels = toy()
    N, F, Nc, Fc = st.pooled_counts(nodes, is_filled, codes)
    assert np.isclose(st.pooled_score(N, F, Nc, Fc), scores.homophily_table(filled, closed, labels)["simplicial_score_3"])
    assert np.isclose(np.exp(st.pooled_log_odds(N, F, Nc, Fc)), scores.odds_ratio(Fc / F, Nc / N))


def test_shuffle_pvalue():
    """Two-sided p with ties and +1: an extreme score gets 2 / (B + 1); an undefined one gets NaN."""
    null = np.linspace(0.9, 1.1, 99)
    assert st.shuffle_pvalue(2.0, null) == 2 / 100
    assert st.shuffle_pvalue(1.0, np.ones(99)) == 1.0
    assert np.isnan(st.shuffle_pvalue(np.nan, null))


def test_jackknife_matches_brute_force():
    """The jackknife from per-node counts equals deleting each node and rescoring."""
    (nodes, is_filled, codes), _, _, _ = toy()
    theta = []
    for v in range(len(codes)):
        keep = ~(nodes == v).any(axis=1)
        theta.append(st.pooled_score(*st.pooled_counts(nodes[keep], is_filled[keep], codes)))
    theta = np.array(theta)[~np.isnan(theta)]
    se = np.sqrt((len(theta) - 1) / len(theta) * ((theta - theta.mean()) ** 2).sum())
    assert np.isclose(st.jackknife_se(nodes, is_filled, codes), se)


def test_bh_qvalues():
    """BH q-values by hand, with a NaN left out."""
    q = st.bh_qvalues([0.01, 0.04, np.nan, 0.03, 0.5])
    assert np.allclose(q[[0, 1, 3, 4]], [0.04, 0.16 / 3, 0.16 / 3, 0.5]) and np.isnan(q[2])


def test_verdict_order():
    """Not computable, then constrained by counts, then distinguishable, then not distinguishable."""
    base = {"score": 1.5, "Nc": 50, "unfilled_total": 100, "s_min": 0.0, "s_max": 2.0,
            "q_perm": 0.01, "jack_lo": 1.2, "jack_hi": 1.8, "null_mean": 1.0}
    assert st.verdict(base) == "distinguishable"
    assert st.verdict(base | {"Nc": 4}) == "not_computable"
    assert st.verdict(base | {"unfilled_total": 9}) == "constrained"
    assert st.verdict(base | {"score": 1.03, "s_max": 1.04, "jack_lo": 1.01, "jack_hi": 1.035}) == "constrained"
    assert st.verdict(base | {"q_perm": 0.2}) == "not_distinguishable"
    assert st.verdict(base | {"jack_lo": 0.9}) == "not_distinguishable"
