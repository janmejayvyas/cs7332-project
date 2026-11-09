"""Is the score useful? Node classification with and without the triangles, on synthetic and real complexes.

Synthetic complexes (homophily.gnn): n = 750 nodes, m = 2 or 4 equal classes, average degree 12,
rho1 = 1, 2 or 4, 20 skeletons per (m, rho1) cell. Each skeleton gets five triangle-homophily
levels rho2 = 0.25 ... 4 with fill fraction 0.3, all sharing the skeleton's uniform numbers,
features and splits (3 stratified 10/10/80 splits). Models MLP, GCN, GCN-tri, HGNN (w_tri 1 or 4),
HGNN-edge, HGNN-tri; grid lr x dropout; early stopping and selection on validation accuracy. A
complex's accuracy is the mean test accuracy of the selected runs over its 3 splits.
- Feature scale: calibrated so that the MLP's mean test accuracy is about 0.70 (m = 2) or 0.55
  (m = 4) on 20 draws per scale, then checked on 30 fresh draws.
- Exact control: MLP, GCN and HGNN-edge never see the triangles, so their logits must be
  bit-identical across the five rho2 levels of a skeleton.
- Hypotheses on within-skeleton contrasts of HGNN accuracy, with 2,000 stratified bootstrap
  resamples of the skeletons within each cell (percentile 95% intervals): H1 acc(rho2 = 4) -
  acc(0.25) > 0 in at least 5 of 6 cells; H2 acc(4) - acc(1) > 0 in at least 5 of 6; H3 acc(0.25) -
  acc(1) < 0 in at least 3 of the 4 cells with rho1 = 2 or 4. Supported if that many intervals
  exclude 0 in the predicted direction, not supported if fewer point estimates are in that
  direction, inconclusive otherwise. H4: Spearman(G, s^S_3) - Spearman(G, s^H_3) > 0 over the 600
  complexes, G = HGNN - HGNN-edge. The same with Delta = HGNN - GCN is exploratory.
- Decomposition: the architecture part HGNN-edge - GCN and the triangle part HGNN - HGNN-edge.

Real complexes: nine datasets (cont-village's node ids collide across households; hosp-DAWN and
clicks-trivago have hundreds of classes). The ScoreData filled edges and triangles; classes with
fewer than 10 labelled nodes are left out of the splits and the evaluation. Five stratified
10/10/80 splits; the input is a learnable embedding of width 64 per node, so every model learns from
the structure alone. Models MLP, GCN, GCN-tri, HGNN, HGNN-edge, and GCN-str (edge weight
log(1 + strength)) on the contact networks; selection on validation macro-F1. Label propagation on
the graph and on the hypergraph (w_tri 1 or 4), alpha 0.5, 0.9 or 0.99. Gaps in test macro-F1 per
split: HGNN - GCN, G = HGNN - HGNN-edge (the triangle gain), HGNN-edge - GCN, GCN-tri - GCN,
hypergraph LP - graph LP and GCN-str - GCN; recovery = (GCN-str - GCN) / (GCN-tri - GCN).
coauth-dblp's neural-network results are left out of the cross-dataset statistics (most runs select
an epoch near 0); its label propagation is kept. Cross-dataset Spearman of each gap with s^H_2,
s^H_3 (code and paper baselines) and s^S_3 over the other eight datasets.

Runs on the CPU with one thread per process; bills-house and coauth-dblp run on the GPU in
deterministic mode. Units of work are cached in data/cache/graph_learning/. Writes
results/graph_learning/: synthetic_*.csv and real_*.csv.
"""
import os

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")

import hashlib
import warnings
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from scipy import stats

from homophily import data, gnn, scores

OUT = data.RESULTS / "graph_learning"
CACHE = data.CACHE / "graph_learning"
SEED = 20261103
WORKERS = 18
# synthetic
N, AVG_DEGREE, FILL = 750, 12, 0.3
MS, RHO1, RHO2 = (2, 4), (1, 2, 4), (0.25, 0.5, 1, 2, 4)
SKELETONS, SPLITS, RESAMPLES = 20, 3, 2000
TARGET = {2: 0.70, 4: 0.55}
SCALES = np.round(np.arange(0.5, 2.51, 0.05), 2)
MODELS = ["MLP", "GCN", "GCN-tri", "HGNN", "HGNN-edge", "HGNN-tri"]
INVARIANT = ["MLP", "GCN", "HGNN-edge"]
CELLS = [(m, r) for m in MS for r in RHO1]
# real
REAL = ["cont-hospital", "cont-workplace-13", "email-Enron", "cont-workplace-15", "cont-primary-school",
        "bills-senate", "cont-high-school", "bills-house", "coauth-dblp"]
GPU = ["bills-house", "coauth-dblp"]
REAL_MODELS = ["MLP", "GCN", "GCN-tri", "HGNN", "HGNN-edge", "GCN-str"]
REAL_SPLITS = 5
GAPS = {"HGNN - GCN": ("HGNN", "GCN"), "G = HGNN - HGNN-edge": ("HGNN", "HGNN-edge"),
        "HGNN-edge - GCN": ("HGNN-edge", "GCN"), "GCN-tri - GCN": ("GCN-tri", "GCN"),
        "hypergraph LP - graph LP": ("hypergraph LP", "graph LP"), "GCN-str - GCN": ("GCN-str", "GCN")}
THREE = ["cont-workplace-15", "cont-primary-school", "cont-high-school"]
warnings.filterwarnings("ignore")
np.seterr(all="ignore")
_DATA = {}


def init():
    """One thread per process and deterministic algorithms (CPU and GPU)."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def unit_path(unit):
    """The cache file of one unit."""
    if unit[0] == "calibration":
        return CACHE / f"calibration_m{unit[1]}_a{unit[2]:.2f}_b{unit[4]}.csv"
    if unit[0] == "complex":
        return CACHE / f"m{unit[1]}_r{unit[2]}_rep{unit[3]:02d}_rho{unit[4]:g}.csv"
    kind, dataset, model, split = unit
    return CACHE / f"{dataset}_{kind}_{model}_s{split}.csv"


def run_unit(unit):
    """Run one unit and write its CSV."""
    rows = {"calibration": run_calibration, "complex": run_complex, "fit": run_fits, "lp": run_lp}[unit[0]](unit)
    pd.DataFrame(rows).to_csv(unit_path(unit), index=False)
    print(unit_path(unit).name, flush=True)


# SYNTHETIC COMPLEXES

def means():
    """The fixed class means of the study."""
    return gnn.class_means(np.random.default_rng([SEED, 9]))


def synthetic_seed(*key):
    """A torch seed for one (draw, split), shared by every model, grid point and rho2 level."""
    return int(np.random.default_rng([SEED, 19, *key]).integers(2 ** 31))


def fit_all(model, x, labels, inp, split, seed, m):
    """Every grid point of one model on one split: validation accuracy and loss, epochs, test accuracy
    and a SHA-256 of the logits; the selected run is flagged."""
    tr, va, te = split
    runs = []
    for i, (lr, dropout, w) in enumerate(gnn.grid(model)):
        r = gnn.fit(model, x, torch.from_numpy(labels), inp(w), torch.from_numpy(tr), torch.from_numpy(va), lr, dropout, seed, m)
        logits = r["logits"].numpy()
        runs.append({"model": model, "grid_index": i, "lr": lr, "dropout": dropout, "w_tri": w if model == "HGNN" else None,
                     "val_score": r["val_score"], "val_loss": r["val_loss"], "best_epoch": r["best_epoch"],
                     "epochs_run": r["epochs_run"], "test_acc": float((logits[te].argmax(1) == labels[te]).mean()),
                     "logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest()})
    sel = gnn.select(runs)
    return [r | {"selected": i == sel} for i, r in enumerate(runs)]


def run_calibration(unit):
    """MLP test accuracy at one feature scale over a number of draws (features and splits only)."""
    _, m, scale, draws, base = unit
    labels, mu, rows = gnn.balanced_labels(N, m), means(), []
    for c in range(draws):
        rng = np.random.default_rng([SEED, base, m, c])
        x = torch.from_numpy((scale * mu[labels] + rng.standard_normal((N, 16))).astype(np.float32))
        for s, split in enumerate(gnn.splits(labels, SPLITS, rng)):
            sel = [r for r in fit_all("MLP", x, labels, lambda w: {}, split, synthetic_seed(base, m, c, s), m) if r["selected"]][0]
            rows.append({"m": m, "scale": scale, "draw": c, "split": s, "test_acc": sel["test_acc"]})
    return rows


def run_complex(unit):
    """All models, splits and grid points on one complex (skeleton x rho2), and its diagnostics."""
    _, m, r1i, rep, rho2, scale = unit
    rng = np.random.default_rng([SEED, 9, m, r1i, rep])
    labels, edges, tri, u = gnn.skeleton(N, m, RHO1[r1i], AVG_DEGREE, rng)
    x = torch.from_numpy((scale * means()[labels] + rng.standard_normal((N, 16))).astype(np.float32))
    splits = gnn.splits(labels, SPLITS, rng)
    filled, p2, q2 = gnn.triangle_fill(tri, labels, u, rho2, FILL)
    lab = dict(enumerate(labels.tolist()))
    f = {2: edges, 3: tri[filled]}
    code = scores.homophily_table(f, {3: tri}, lab)
    paper = scores.homophily_table(f, {3: tri}, lab, baseline="paper")
    key = {"m": m, "rho1": RHO1[r1i], "rep": rep, "rho2": rho2}
    diag = {"p2": p2, "q2": q2, "pi": gnn.same_class(tri, labels).mean(), "filled_fraction": filled.mean(),
            "n_edges": len(edges), "n_closed": len(tri), "sS3": code["simplicial_score_3"],
            "sH3": code["hypergraph_score_3"], "sH3_all": paper["hypergraph_score_3"]}
    rows = []
    for model in MODELS:
        for s, split in enumerate(splits):
            inp = lambda w: gnn.inputs(model, edges, tri[filled], N, w)
            rows += [key | {"split": s} | r | diag for r in fit_all(model, x, labels, inp, split, synthetic_seed(m, r1i, rep, s), m)]
    return rows


def run(units):
    """Run the units that are not cached yet and read them all."""
    todo = [u for u in units if not unit_path(u).exists()]
    print(f"{len(todo)} of {len(units)} units to run", flush=True)
    with get_context("spawn").Pool(WORKERS, initializer=init) as pool:
        pool.map(run_unit, todo, chunksize=1)
    return pd.concat([pd.read_csv(unit_path(u)) for u in units], ignore_index=True)


def calibrate():
    """Feature scale per m: linear interpolation of the mean MLP accuracy over the scale grid at the
    target, then a check on 30 fresh draws."""
    grid = run([("calibration", m, a, 20, 90) for m in MS for a in SCALES])
    curve = grid.groupby(["m", "scale"])["test_acc"].mean().reset_index()
    curve.to_csv(OUT / "synthetic_calibration.csv", index=False)
    chosen = {}
    for m, c in curve.groupby("m"):
        acc, a = c["test_acc"].to_numpy(), c["scale"].to_numpy()
        i = int(np.argmax(acc >= TARGET[m]))
        chosen[m] = round(float(a[i - 1] + (TARGET[m] - acc[i - 1]) * (a[i] - a[i - 1]) / (acc[i] - acc[i - 1])), 3)
    check = run([("calibration", m, chosen[m], 30, 91) for m in MS])
    summary = []
    for m in MS:
        per_draw = check[check["m"] == m].groupby("draw")["test_acc"].mean()
        summary.append({"m": m, "target": TARGET[m], "scale": chosen[m], "check_draws": len(per_draw),
                        "check_mean_test_acc": per_draw.mean(), "check_se": per_draw.std() / np.sqrt(len(per_draw))})
    pd.DataFrame(summary).to_csv(OUT / "synthetic_calibration_summary.csv", index=False)
    return chosen


def array(table, col):
    """Values of one column as an array (cells, skeletons, rho2 levels)."""
    s = table.set_index(["m", "rho1", "rep", "rho2"])[col]
    return np.array([[[s.loc[(m, r, rep, lv)] for lv in RHO2] for rep in range(SKELETONS)] for m, r in CELLS])


def boot(x, idx):
    """Cell means of per-skeleton values x (cells, skeletons) and their bootstrap distribution."""
    return x.mean(1), x[np.arange(len(CELLS))[None, :, None], idx].mean(-1)


def ci(b):
    """Percentile 95% interval over the bootstrap axis."""
    return np.quantile(b, [0.025, 0.975], axis=0)


def spearman_difference(G, a, b, idx):
    """Spearman(G, a), Spearman(G, b) and the bootstrap distribution of both."""
    rho = lambda g, x: stats.spearmanr(g.ravel(), x.ravel()).statistic
    cells = np.arange(len(CELLS))[:, None]
    bs = np.array([[rho(G[cells, i], a[cells, i]), rho(G[cells, i], b[cells, i])] for i in idx])
    return rho(G, a), rho(G, b), bs


def hypotheses(acc, diag, idx):
    """H1-H4 and the Delta wording: cell contrasts, hypothesis rows and the H4 table."""
    li = {lv: i for i, lv in enumerate(RHO2)}
    eligible = {"all": np.ones(len(CELLS), bool), "h3": np.array([r in (2, 4) for _, r in CELLS])}
    A, Dl = acc["HGNN"], acc["HGNN"] - acc["GCN"]
    spec = [("H1", "acc_HGNN(4) - acc_HGNN(0.25)", A[:, :, li[4]] - A[:, :, li[0.25]], 1, 5, "all"),
            ("H2", "acc_HGNN(4) - acc_HGNN(1)", A[:, :, li[4]] - A[:, :, li[1]], 1, 5, "all"),
            ("H3", "acc_HGNN(0.25) - acc_HGNN(1)", A[:, :, li[0.25]] - A[:, :, li[1]], -1, 3, "h3"),
            ("H1 (original, Delta)", "H1 original", Dl[:, :, li[4]] - Dl[:, :, li[0.25]], 1, 5, "all"),
            ("H2 (original, Delta)", "H2 original", Dl[:, :, li[4]], 1, 5, "all"),
            ("H3 (original, Delta)", "H3 original", Dl[:, :, li[0.25]], -1, 3, "h3")]
    cells, hyp = [], []
    for h, contrast, x, sign, K, el in spec:
        est, b = boot(x, idx)
        lo, hi = ci(b)
        ci_ok, pt_ok = (lo > 0, est > 0) if sign > 0 else (hi < 0, est < 0)
        e = eligible[el]
        n_ci, n_pt = int(ci_ok[e].sum()), int(pt_ok[e].sum())
        for c, (m, r) in enumerate(CELLS):
            cells.append({"hypothesis": h, "contrast": contrast, "m": m, "rho1": r, "eligible": bool(e[c]), "estimate": est[c],
                          "ci_low": lo[c], "ci_high": hi[c], "ci_excludes_0_in_direction": bool(ci_ok[c])})
        hyp.append({"hypothesis": h, "role": "exploratory (original wording)" if "original" in h else "verdict",
                    "rule": f"{'>' if sign > 0 else '<'} 0 in >= {K} of {int(e.sum())} cells", "cells_ci_excluding_0": n_ci,
                    "cells_point_in_direction": n_pt,
                    "verdict": "supported" if n_ci >= K else "not supported" if n_pt < K else "inconclusive"})
    h4 = []
    for name, G, role in (("H4", A - acc["HGNN-edge"], "verdict"), ("H4 (original, Delta)", Dl, "exploratory (original wording)")):
        for definition, sh in (("code baseline (primary)", "sH3"), ("paper baseline (sensitivity)", "sH3_all")):
            ra, rb, bs = spearman_difference(G, diag["sS3"], diag[sh], idx)
            lo, hi = ci(bs[:, 0] - bs[:, 1])
            v = "supported" if lo > 0 else "not supported" if ra - rb <= 0 else "inconclusive"
            if name == "H4":
                (la, ha), (lb, hb) = ci(bs[:, 0]), ci(bs[:, 1])
                h4.append({"sH3_definition": definition, "complexes": G.size, "spearman_G_sS3": ra, "spearman_G_sS3_ci_low": la,
                           "spearman_G_sS3_ci_high": ha, "spearman_G_sH3": rb, "spearman_G_sH3_ci_low": lb,
                           "spearman_G_sH3_ci_high": hb, "difference": ra - rb, "ci_low": lo, "ci_high": hi, "verdict": v})
            if sh == "sH3":
                hyp.append({"hypothesis": name, "role": role, "rule": "Spearman(G, s^S_3) - Spearman(G, s^H_3) > 0, CI excluding 0",
                            "estimate": ra - rb, "ci_low": lo, "ci_high": hi, "verdict": v})
            elif name == "H4":
                hyp.append({"hypothesis": "H4 (paper s^H_3)", "role": "sensitivity", "rule": "as H4 with the paper baseline",
                            "estimate": ra - rb, "ci_low": lo, "ci_high": hi, "verdict": v})
    return pd.DataFrame(cells), pd.DataFrame(hyp), pd.DataFrame(h4)


def decomposition(acc, idx):
    """Cell means (m, rho1, rho2) of model differences, with bootstrap intervals."""
    pairs = {"Delta = HGNN - GCN": ("HGNN", "GCN"), "architecture = HGNN-edge - GCN": ("HGNN-edge", "GCN"),
             "triangles G = HGNN - HGNN-edge": ("HGNN", "HGNN-edge"), "GCN-tri - GCN": ("GCN-tri", "GCN"),
             "HGNN-tri - HGNN": ("HGNN-tri", "HGNN"), "GCN - MLP": ("GCN", "MLP"), "HGNN - MLP": ("HGNN", "MLP"),
             "HGNN-tri - MLP": ("HGNN-tri", "MLP")}
    rows = []
    for name, (a, b) in pairs.items():
        for li, lv in enumerate(RHO2):
            est, bs = boot(acc[a][:, :, li] - acc[b][:, :, li], idx)
            lo, hi = ci(bs)
            rows += [{"quantity": name, "m": m, "rho1": r, "rho2": lv, "estimate": est[c], "ci_low": lo[c], "ci_high": hi[c]}
                     for c, (m, r) in enumerate(CELLS)]
    return pd.DataFrame(rows)


def synthetic():
    """The synthetic study: calibration, every complex, the exact control, hypotheses and decomposition."""
    scale = calibrate()
    units = [("complex", m, r1i, rep, rho2, scale[m]) for m in MS for r1i in range(len(RHO1)) for rep in range(SKELETONS)
             for rho2 in RHO2]
    fits = run(units)
    keys = ["m", "rho1", "rep", "rho2"]

    inv = fits[fits["model"].isin(INVARIANT)]
    groups = inv.groupby(["m", "rho1", "rep", "model", "split", "grid_index"])["logits_sha256"].nunique()
    exact = [{"check": "all", "groups": len(groups), "n_mismatch": int((groups > 1).sum())}]
    exact += [{"check": mod, "groups": len(g), "n_mismatch": int((g > 1).sum())} for mod, g in groups.groupby(level="model")]
    pd.DataFrame(exact).to_csv(OUT / "synthetic_exact_control.csv", index=False)

    sel = fits[fits["selected"]]
    complex_acc = sel.groupby(["model"] + keys)["test_acc"].mean().reset_index()
    complex_acc.to_csv(OUT / "synthetic_complex_accuracy.csv", index=False)
    diag = fits.drop_duplicates(keys)[keys + ["p2", "q2", "pi", "filled_fraction", "n_edges", "n_closed", "sS3", "sH3", "sH3_all"]]
    diag.to_csv(OUT / "synthetic_complex_diagnostics.csv", index=False)

    acc = {mod: array(complex_acc[complex_acc["model"] == mod], "test_acc") for mod in MODELS}
    dg = {c: array(diag, c) for c in ("sS3", "sH3", "sH3_all")}
    idx = np.random.default_rng([SEED, 99]).integers(0, SKELETONS, size=(RESAMPLES, len(CELLS), SKELETONS))
    cells, hyp, h4 = hypotheses(acc, dg, idx)
    cells.to_csv(OUT / "synthetic_cell_contrasts.csv", index=False)
    hyp.to_csv(OUT / "synthetic_hypotheses.csv", index=False)
    h4.to_csv(OUT / "synthetic_h4.csv", index=False)
    main = cells[cells["hypothesis"].isin(["H1", "H2", "H3"])]
    main.groupby("hypothesis")["estimate"].agg(min_estimate="min", max_estimate="max").reset_index().to_csv(
        OUT / "synthetic_hypothesis_ranges.csv", index=False)
    dec = decomposition(acc, idx)
    dec.to_csv(OUT / "synthetic_decomposition.csv", index=False)
    parts = {"architecture": "architecture = HGNN-edge - GCN", "triangle": "triangles G = HGNN - HGNN-edge"}
    pd.DataFrame([{"part": p, "min": dec[dec["quantity"] == q]["estimate"].min(), "max": dec[dec["quantity"] == q]["estimate"].max()}
                  for p, q in parts.items()]).to_csv(OUT / "synthetic_decomposition_ranges.csv", index=False)
    complex_acc.groupby(["model", "m", "rho1", "rho2"])["test_acc"].mean().reset_index().to_csv(
        OUT / "synthetic_model_accuracy.csv", index=False)


# REAL COMPLEXES

def prepared(dataset):
    """Complex, labels of the classes with at least 10 nodes, splits and (contact networks) edge
    strengths of one dataset."""
    if dataset not in _DATA:
        ids, edges, tri, closed, labels = gnn.real_complex(dataset)
        y, keep = gnn.primary_labels(ids, labels)
        rng = np.random.default_rng([SEED, 10, REAL.index(dataset)])
        w = gnn.strength(dataset, ids, edges) if dataset in data.CONTACT else None
        _DATA[dataset] = {"ids": ids, "edges": edges, "tri": tri, "closed": closed, "y": y, "classes": len(keep),
                          "splits": gnn.splits(y, REAL_SPLITS, rng), "strength": w}
    return _DATA[dataset]


def real_seed(dataset, split):
    """The torch seed of one (dataset, split), shared by every model and grid point."""
    return int(np.random.default_rng([SEED, 11, REAL.index(dataset), split]).integers(2 ** 31))


def test_metrics(pred, y, te, n_classes):
    """Test macro-F1 and accuracy."""
    return {"test_macro_f1": gnn.macro_f1(pred[te], y[te], n_classes), "test_acc": float((pred[te] == y[te]).mean())}


def run_fits(unit):
    """Every grid point of one model on one split of a real dataset; the selected one is flagged."""
    _, dataset, model, split = unit
    d = prepared(dataset)
    n, C = len(d["ids"]), d["classes"]
    tr, va, te = (torch.from_numpy(s) for s in d["splits"][split])
    y = torch.from_numpy(np.where(d["y"] >= 0, d["y"], 0))
    device = "cuda" if dataset in GPU else "cpu"
    rows = []
    for lr, dropout, w in gnn.grid(model):
        inp = gnn.inputs(model, d["edges"], d["tri"], n, w, d["strength"])
        r = gnn.fit(model, torch.empty(n, 0), y, inp, tr, va, lr, dropout, real_seed(dataset, split), C, "macro_f1",
                    n, device, 64)
        rows.append({"dataset": dataset, "model": model, "split": split, "lr": lr, "dropout": dropout,
                     "w_tri": w if model == "HGNN" else None, "device": device, "val_macro_f1": r["val_score"],
                     "val_loss": r["val_loss"], "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                     **test_metrics(r["logits"].argmax(1).numpy(), d["y"], d["splits"][split][2], C)})
    sel = gnn.select([{"val_score": r["val_macro_f1"], "val_loss": r["val_loss"]} for r in rows])
    for i, r in enumerate(rows):
        r["selected"] = i == sel
    return rows


def run_lp(unit):
    """Graph and hypergraph label propagation on one split, each selected by validation macro-F1
    (then grid order: alpha, then w_tri)."""
    _, dataset, _, split = unit
    d = prepared(dataset)
    n, C, y = len(d["ids"]), d["classes"], d["y"]
    tr, va, te = d["splits"][split]
    rows = []
    for method, ws in (("graph LP", [None]), ("hypergraph LP", gnn.W_TRI)):
        ops = {w: gnn.graph_operator(d["edges"], n) if w is None else gnn.hypergraph_operator(d["edges"], d["tri"], n, w) for w in ws}
        runs = []
        for alpha in gnn.ALPHAS:
            for w in ws:
                pred = gnn.propagate(ops[w], y, tr, C, alpha)
                runs.append({"dataset": dataset, "model": method, "split": split, "alpha": alpha, "w_tri": w,
                             "val_macro_f1": gnn.macro_f1(pred[va], y[va], C), **test_metrics(pred, y, te, C)})
        sel = min(range(len(runs)), key=lambda i: (-runs[i]["val_macro_f1"], i))
        rows += [r | {"selected": i == sel} for i, r in enumerate(runs)]
    return rows


def gaps_table(sel):
    """Per dataset and gap: mean, SD, smallest and largest per-split gap in test macro-F1, the number of
    positive splits and the mean gap in test accuracy."""
    rows = []
    for d in REAL:
        s = sel[sel["dataset"] == d].set_index(["model", "split"])
        for gap, (a, b) in GAPS.items():
            if a not in s.index.get_level_values(0) or b not in s.index.get_level_values(0):
                continue
            g = s.loc[a, "test_macro_f1"] - s.loc[b, "test_macro_f1"]
            rows.append({"dataset": d, "gap": gap, "mean": g.mean(), "sd": g.std(), "min": g.min(), "max": g.max(),
                         "splits": len(g), "splits_positive": int((g > 0).sum()),
                         "mean_accuracy": (s.loc[a, "test_acc"] - s.loc[b, "test_acc"]).mean(),
                         "informative": not (d == "coauth-dblp" and "LP" not in gap)})
    return pd.DataFrame(rows)


def real():
    """The real-data study: every fit and label propagation, gaps, recovery and Spearman correlations."""
    units = [("fit", d, m, s) for d in reversed(REAL) for m in REAL_MODELS if m != "GCN-str" or d in data.CONTACT
             for s in range(REAL_SPLITS)]
    units += [("lp", d, None, s) for d in reversed(REAL) for s in range(REAL_SPLITS)]
    todo = [u for u in units if not unit_path(u).exists()]
    print(f"{len(todo)} of {len(units)} units to run", flush=True)
    ctx = get_context("spawn")
    with ctx.Pool(WORKERS, initializer=init) as cpu, ctx.Pool(1, initializer=init) as gpu:
        jobs = [(gpu if u[1] in GPU and u[0] == "fit" else cpu).apply_async(run_unit, (u,)) for u in todo]
        for j in jobs:
            j.get()

    rows = pd.concat([pd.read_csv(unit_path(u)) for u in units], ignore_index=True)
    sel = rows[rows["selected"]].drop(columns="selected")
    sel.to_csv(OUT / "real_selected.csv", index=False)
    fits = rows[rows["model"].isin(REAL_MODELS)]
    training = fits.groupby(["dataset", "model"], sort=False).agg(
        fits=("epochs_run", "size"), mean_epochs_run=("epochs_run", "mean"), best_epoch_median=("best_epoch", "median"),
        share_best_epoch_0=("best_epoch", lambda e: (e == 0).mean())).reset_index()
    training.to_csv(OUT / "real_training.csv", index=False)

    info, diag = [], []
    for d in REAL:
        p = prepared(d)
        labelled = {i: int(c) for i, c in enumerate(p["y"].tolist()) if c >= 0}
        f = {2: p["edges"], 3: p["tri"]}
        code = scores.homophily_table(f, {3: p["closed"]}, labelled)
        paper = scores.homophily_table(f, {3: p["closed"]}, labelled, baseline="paper")
        diag.append({"dataset": d, "sH2": code["dyadic_score"], "sH2_all": paper["dyadic_score"], "sH3": code["hypergraph_score_3"],
                     "sH3_all": paper["hypergraph_score_3"], "sS3": code["simplicial_score_3"]})
        deg = np.bincount(p["edges"].ravel(), minlength=len(p["ids"]))
        info.append({"dataset": d, "nodes": len(p["ids"]), "edges": len(p["edges"]), "filled_triangles": len(p["tri"]),
                     "closed_triangles": len(p["closed"]), "labelled": int((p["y"] >= 0).sum()), "classes": p["classes"],
                     "labelled_isolated": int(((deg == 0) & (p["y"] >= 0)).sum()), "train": len(p["splits"][0][0]),
                     "val": len(p["splits"][0][1]), "test": len(p["splits"][0][2])})
    pd.DataFrame(info).to_csv(OUT / "real_datasets.csv", index=False)
    diag = pd.DataFrame(diag).set_index("dataset")
    diag.to_csv(OUT / "real_diagnostics.csv")

    gaps = gaps_table(sel)
    gaps.to_csv(OUT / "real_gaps.csv", index=False)
    g3 = gaps[gaps["dataset"].isin(THREE)].set_index("gap")
    pd.DataFrame([{"summary": "triangle_gain_min_mean", "value": g3.loc["G = HGNN - HGNN-edge", "mean"].min()},
                  {"summary": "triangle_gain_max_mean", "value": g3.loc["G = HGNN - HGNN-edge", "mean"].max()},
                  {"summary": "lp_gain_min_mean", "value": g3.loc["hypergraph LP - graph LP", "mean"].min()},
                  {"summary": "lp_gain_max_mean", "value": g3.loc["hypergraph LP - graph LP", "mean"].max()}]).to_csv(
        OUT / "real_gap_summary.csv", index=False)

    contact = data.CONTACT
    m = sel[sel["dataset"].isin(contact)].groupby(["dataset", "model"])["test_macro_f1"].mean().unstack()
    rec = pd.DataFrame({"dataset": contact, "GCN": m.loc[contact, "GCN"].values, "GCN-tri": m.loc[contact, "GCN-tri"].values,
                        "GCN-str": m.loc[contact, "GCN-str"].values})
    rec["gain_tri"] = rec["GCN-tri"] - rec["GCN"]
    rec["gain_str"] = rec["GCN-str"] - rec["GCN"]
    rec["recovery"] = rec["gain_str"] / rec["gain_tri"]
    rec.to_csv(OUT / "real_recovery.csv", index=False)

    sp = []
    g8 = gaps[gaps["dataset"] != "coauth-dblp"]
    for gap in GAPS:
        if gap == "GCN-str - GCN":
            continue
        g = g8[g8["gap"] == gap].set_index("dataset")
        for metric, col in (("macro-F1 (primary)", "mean"), ("accuracy", "mean_accuracy")):
            for sc in ("sH2", "sH3", "sH3_all", "sS3"):
                rho, p = stats.spearmanr(g[col], diag.loc[g.index, sc])
                sp.append({"gap": gap, "metric": metric, "score": sc, "n_datasets": len(g), "spearman": rho, "p_descriptive_only": p})
    pd.DataFrame(sp).to_csv(OUT / "real_spearman.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    init()
    synthetic()
    real()
    print(pd.read_csv(OUT / "synthetic_hypotheses.csv").round(4).to_string())
    print(pd.read_csv(OUT / "real_gaps.csv").round(3).to_string())
