"""Is a score distinguishable from chance? Label shuffle, Fisher's test, node jackknife, BH and verdicts.

Everything works on the counts of the candidate (closed) k-sets of one dataset and size:
N candidates, F filled, Nc same-class candidates, Fc same-class filled; s^S_k = (Fc / F) / (Nc / N).
- Label shuffle: labels are permuted among the labelled nodes with the complex fixed. The p-value
  is two-sided (twice the smaller tail), ties counted, +1 corrected, so its minimum is 2 / (B + 1).
- Fisher's exact test on (same-class or not) x (filled or not) is the fill shuffle. It treats
  overlapping candidates as independent, so it overstates significance.
- Node jackknife: deleting a node removes exactly the candidates that contain it, so every
  leave-one-node-out score follows from per-node counts. 95% interval: score +- 1.96 SE.
- Verdicts, checked in this order:
  not computable: fewer than 5 same-class candidates, or no score;
  constrained by counts: fewer than 10 unfilled candidates, or less than 0.05 of headroom (the
  distance from 1 to the attainable bound in the direction the score deviates);
  distinguishable: BH q < 0.05 and the jackknife interval excludes the shuffled-null mean;
  not distinguishable: everything else.
"""
import numpy as np
from scipy import stats

from . import scores

Z = 1.96
ALPHA = 0.05
MIN_SAME = 5
MIN_UNFILLED = 10
HEADROOM = 0.05
VERDICTS = ["distinguishable", "not_distinguishable", "constrained", "not_computable"]


def candidate_table(filled, closed, labels):
    """The labelled candidate k-sets as node indices 0..n-1 (n labelled nodes), their filled flags
    and the class code of each labelled node."""
    ids = np.array(sorted(labels))
    codes = np.array([labels[i] for i in ids])
    cand = scores.labelled(closed, labels)
    target = set(map(tuple, scores.labelled(filled, labels).tolist()))
    is_filled = np.array([c in target for c in map(tuple, cand.tolist())], dtype=bool)
    return np.searchsorted(ids, cand), is_filled, codes


def pooled_counts(nodes, is_filled, codes):
    """N, F, Nc, Fc of the candidates for one labelling of the nodes."""
    c = codes[nodes]
    same = (c == c[:, :1]).all(axis=1)
    return len(nodes), int(is_filled.sum()), int(same.sum()), int((same & is_filled).sum())


def pooled_score(N, F, Nc, Fc):
    """Eq. 4 from the counts, (Fc / F) / (Nc / N); NaN without a same-class candidate."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.float64(Fc) / F / (np.float64(Nc) / N)


def pooled_log_odds(N, F, Nc, Fc):
    """log r, the log odds ratio of being same-class for filled sets against candidates:
    log [Fc (N - Nc)] - log [(F - Fc) Nc]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.float64(Fc) * (N - Nc) / ((np.float64(F) - Fc) * Nc))


def shuffle_null(nodes, is_filled, codes, n_shuffles, rng):
    """Scores under label shuffles. When every candidate is filled the score is exactly 1 under any
    labelling with a same-class candidate, so the null is 1 without shuffling."""
    N, F, Nc, _ = pooled_counts(nodes, is_filled, codes)
    if F == N:
        return np.full(n_shuffles, 1.0 if Nc > 0 else np.nan)
    return np.array([pooled_score(*pooled_counts(nodes, is_filled, rng.permutation(codes))) for _ in range(n_shuffles)])


def shuffle_pvalue(obs, null):
    """Two-sided label-shuffle p: twice the smaller tail, ties counted, +1 corrected, at most 1.
    Shuffles with an undefined score are dropped; NaN when the observed score is undefined."""
    null = null[~np.isnan(null)]
    if np.isnan(obs) or len(null) == 0:
        return np.nan
    tie = np.isclose(null, obs, rtol=1e-10, atol=1e-12)
    hi = (1 + ((null > obs) | tie).sum()) / (len(null) + 1)
    lo = (1 + ((null < obs) | tie).sum()) / (len(null) + 1)
    return min(1.0, 2 * min(hi, lo))


def fisher_pvalue(N, F, Nc, Fc):
    """Two-sided Fisher exact test on (same-class or not) x (filled or not); NaN without a same-class candidate."""
    if Nc == 0:
        return np.nan
    return stats.fisher_exact([[Fc, Nc - Fc], [F - Fc, (N - Nc) - (F - Fc)]], alternative="two-sided")[1]


def leave_one_out_se(counts, per, statistic=pooled_score):
    """Jackknife SE from the counts (N, F, Nc, Fc) and the four counts each node's removal takes
    away; a node whose removal leaves the statistic undefined gives no replicate."""
    theta = statistic(*(c - p for c, p in zip(counts, per)))
    theta = theta[~np.isnan(theta)]
    k = np.float64(len(theta))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt((k - 1) / k * ((theta - theta.mean()) ** 2).sum())


def jackknife_se(nodes, is_filled, codes, statistic=pooled_score):
    """Leave-one-node-out jackknife SE of a statistic of the counts (the score, or pooled_log_odds)."""
    n = len(codes)
    c = codes[nodes]
    same = (c == c[:, :1]).all(axis=1)
    per = [np.bincount(nodes[m].ravel(), minlength=n) for m in (slice(None), is_filled, same, same & is_filled)]
    return leave_one_out_se(pooled_counts(nodes, is_filled, codes), per, statistic)


def pair_counts(edges, member, codes):
    """N, F, Nc, Fc at size 2, where every pair of member nodes (nodes in some labelled edge) is a
    candidate and the edges are the filled ones; N = C(m, 2) and Nc = sum_c C(m_c, 2) are counted,
    never listed. The score is the dyadic score. Codes are 0..K-1."""
    m = np.bincount(codes[member])
    c = codes[edges]
    return int(m.sum() * (m.sum() - 1) // 2), len(edges), int((m * (m - 1) // 2).sum()), int((c[:, 0] == c[:, 1]).sum())


def pair_jackknife_se(edges, member, codes):
    """jackknife_se at size 2: removing a node takes its m - 1 pairs, its edges and its pairs with
    the other member nodes of its class."""
    n = len(codes)
    same = codes[edges[:, 0]] == codes[edges[:, 1]]
    sizes = np.bincount(codes[member], minlength=codes.max() + 1)
    per = [member * (member.sum() - 1), np.bincount(edges.ravel(), minlength=n),
           member * (sizes[codes] - 1), np.bincount(edges[same].ravel(), minlength=n)]
    return leave_one_out_se(pair_counts(edges, member, codes), per)


def candidate_overlap(nodes):
    """The mean number of other candidates sharing a node with a candidate, sum_v d_v (d_v - 1) / N
    with d_v the candidates containing node v: the dependence Fisher's test ignores."""
    d = np.bincount(nodes.ravel())
    return (d * (d - 1)).sum() / len(nodes)


def bh_qvalues(p):
    """Benjamini-Hochberg q-values; NaN p-values are left out and stay NaN."""
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    ranked = p[order] * len(ok) / np.arange(1, len(ok) + 1)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1.0)
    return q


def verdict(row):
    """The verdict of one score (see the module docstring)."""
    up = row["score"] >= 1
    headroom = row["s_max"] - 1 if up else 1 - row["s_min"]
    excludes = row["jack_lo"] > row["null_mean"] or row["jack_hi"] < row["null_mean"]
    if row["Nc"] < MIN_SAME or np.isnan(row["score"]):
        return "not_computable"
    if row["unfilled_total"] < MIN_UNFILLED or headroom < HEADROOM:
        return "constrained"
    if row["q_perm"] < ALPHA and excludes:
        return "distinguishable"
    return "not_distinguishable"


def analyse(nodes, is_filled, codes, n_shuffles, rng):
    """Every per-score quantity for one dataset and size (before BH and verdicts)."""
    null = shuffle_null(nodes, is_filled, codes, n_shuffles, rng)
    return summarise(pooled_counts(nodes, is_filled, codes), null, jackknife_se(nodes, is_filled, codes))


def analyse_pairs(edges, member, codes, n_shuffles, rng):
    """analyse at size 2 (pair_counts): the same label shuffles and jackknife, from counts."""
    null = np.array([pooled_score(*pair_counts(edges, member, rng.permutation(codes))) for _ in range(n_shuffles)])
    return summarise(pair_counts(edges, member, codes), null, pair_jackknife_se(edges, member, codes))


def summarise(counts, null, se):
    """The per-score row from the counts, the shuffled null and the jackknife SE."""
    N, F, Nc, Fc = counts
    score = pooled_score(N, F, Nc, Fc)
    s_min, s_max = scores.bounds(N, F, np.float64(Nc) / N)
    return {"N": N, "F": F, "fill_rate": np.float64(F) / N, "Nc": Nc, "Fc": Fc, "unfilled_total": N - F,
            "score": score, "s_min": s_min, "s_max": s_max, "p_fisher": fisher_pvalue(N, F, Nc, Fc),
            "null_mean": np.nanmean(null), "null_sd": np.nanstd(null, ddof=1), "null_draws": int((~np.isnan(null)).sum()),
            "p_perm": shuffle_pvalue(score, null),
            "se_jack": se, "jack_lo": score - Z * se, "jack_hi": score + Z * se}
