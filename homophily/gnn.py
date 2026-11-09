"""Node classification: synthetic SSBM complexes, real complexes, two-layer models, training and label propagation.

Synthetic complexes: an SSBM edge layer with m equal classes, average degree 12 and
within/between edge ratio rho1; every closed triangle carries one uniform number shared by all
triangle-homophily levels rho2, and fills when it is below p2 (same-class) or q2 (mixed), with
q2 = f / (pi rho2 + 1 - pi), p2 = rho2 q2 (Prop. 2: E[s^S_3] = rho2 / (pi rho2 + 1 - pi)). If p2 or q2
would exceed 1 both are divided by the larger ("fix_ratio"), which keeps rho2 exact. Features are
16-dimensional: scale times a fixed unit class mean plus N(0, I) noise.

Models (two layers, hidden width 64, dropout on the hidden layer):
- MLP: no structure;
- GCN: the skeleton (filled edges);
- GCN-tri: GCN with edge weight 1 + number of filled triangles containing the edge;
- GCN-str: GCN with edge weight log(1 + strength), strength = interactions containing both nodes;
- HGNN: hypergraph convolution on the edges plus the filled triangles, each triangle repeated w_tri
  times (PyG's hyperedge_weight only enters the degree normalisation, not the messages);
- HGNN-edge: hypergraph convolution on the edges only, the architecture control (invariant in rho2);
- HGNN-tri: hypergraph convolution on the filled triangles plus one self hyperedge per node.
A hypergraph convolution is PyG's HypergraphConv without attention, x' = D^-1 H B^-1 H^T x Theta + b
(D node degrees, B hyperedge sizes); its propagation matrix is fixed, so it is built once as a sparse
matrix instead of being recomputed by two scatters in every call (same values to 1e-5, and about
100 times faster).
Training: full-batch Adam, weight decay 5e-4, at most 300 epochs, early stopping after 50 epochs
without a strict improvement of the validation score (accuracy, or macro-F1 on real data), best
epoch restored; the grid lr x dropout (x w_tri for HGNN) is selected by validation score, then
validation loss, then grid order.
Label propagation: Zhou et al. (2004) on the skeleton and Zhou, Huang and Schoelkopf
(2006) on edges plus triangles (weight w_tri), F <- alpha P F + (1 - alpha) Y.
"""
from math import comb

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.nn.dense.linear import Linear

from . import data, linkpred, scores

HIDDEN = 64
GRID = [(lr, dropout) for lr in (0.01, 0.005) for dropout in (0.2, 0.5)]
W_TRI = (1, 4)
ALPHAS = (0.5, 0.9, 0.99)


# SYNTHETIC COMPLEXES

def balanced_labels(n, m):
    """Labels 0..m-1 in consecutive blocks whose sizes differ by at most one."""
    return np.repeat(np.arange(m), [n // m + (c < n % m) for c in range(m)])


def edge_probabilities(labels, rho1, avg_degree):
    """p1 = rho1 q1 with expected average degree avg_degree, from the exact numbers of same-class
    and mixed pairs."""
    n = len(labels)
    within = sum(comb(int(s), 2) for s in np.bincount(labels))
    q1 = avg_degree * n / (2 * (rho1 * within + comb(n, 2) - within))
    return rho1 * q1, q1


def skeleton(n, m, rho1, avg_degree, rng):
    """One SSBM edge layer: labels, edges (i < j), closed triangles and one uniform per triangle."""
    labels = balanced_labels(n, m)
    p1, q1 = edge_probabilities(labels, rho1, avg_degree)
    i, j = np.triu_indices(n, 1)
    keep = rng.random(len(i)) < np.where(labels[i] == labels[j], p1, q1)
    edges = np.column_stack([i[keep], j[keep]])
    tri = scores.as_array(scores.closed_sets(scores.as_set(edges), 3), 3)
    return labels, edges, tri, rng.random(len(tri))


def same_class(ksets, labels):
    """True where all nodes of a k-set share one class."""
    c = labels[ksets]
    return (c == c[:, :1]).all(axis=1)


def triangle_fill(tri, labels, u, rho2, f):
    """Filled-triangle mask for one rho2 level (fix_ratio rule) and the set p2, q2."""
    same = same_class(tri, labels)
    pi = same.mean()
    q2 = f / (pi * rho2 + 1 - pi)
    p2 = rho2 * q2
    top = max(p2, q2, 1.0)
    p2, q2 = p2 / top, q2 / top
    return u < np.where(same, p2, q2), p2, q2


def class_means(rng):
    """Fixed random unit vectors in 16 dimensions, one for each of up to 4 classes."""
    mu = rng.standard_normal((4, 16))
    return mu / np.linalg.norm(mu, axis=1, keepdims=True)


def splits(y, n_splits, rng):
    """Stratified (train, val, test) splits over labelled nodes (y >= 0): per class of size s,
    max(1, round(0.1 s)) train, max(1, round(0.1 s)) validation if s >= 3, the rest test."""
    out = []
    for _ in range(n_splits):
        parts = ([], [], [])
        for c in range(y.max() + 1):
            idx = rng.permutation(np.flatnonzero(y == c))
            a = max(1, round(0.1 * len(idx)))
            b = max(1, round(0.1 * len(idx))) if len(idx) >= 3 else 0
            for p, chunk in zip(parts, (idx[:a], idx[a:a + b], idx[a + b:])):
                p.append(chunk)
        out.append(tuple(np.sort(np.concatenate(p)) for p in parts))
    return out


# REAL COMPLEXES

def real_complex(dataset):
    """ScoreData filled edges and triangles and our closed triangles, over node indices 0..n-1 (the
    labelled nodes and every node of the complex), with the node ids and the ScoreData labels
    (email-Enron: the 147-node file, so node 91 is an unlabelled node of the graph)."""
    labels = data.read_labels(data.PNAS / "ScoreData" / dataset / "labels.csv")
    edges, tri = data.score_filled(dataset, 2), data.score_filled(dataset, 3)
    ids = np.unique(np.concatenate([np.fromiter(labels, np.int64), edges.ravel(), tri.ravel()]))
    index = lambda a: scores.as_array(scores.as_set(np.searchsorted(ids, a)), a.shape[1])
    edges, tri = index(edges), index(tri)
    return ids, edges, tri, scores.as_array(scores.closed_sets(scores.as_set(edges), 3), 3), labels


def primary_labels(ids, labels):
    """Class index of every node (-1 if unlabelled); classes with fewer than 10 labelled nodes
    are left out, their nodes stay in the graph unlabelled. Also returns the kept class codes."""
    codes, sizes = np.unique(np.array(list(labels.values())), return_counts=True)
    keep = codes[sizes >= 10]
    c = np.array([labels.get(v, -1) for v in ids.tolist()])
    return np.where(np.isin(c, keep), np.searchsorted(keep, c), -1), keep


def strength(dataset, ids, edges):
    """Number of interactions (at most 8 nodes) of the timestamped files containing both ends of each edge."""
    events, _ = data.lp_events(dataset)
    B = linkpred.history([ev for ev in events if len(ev) <= scores.MAX_SIZE])["B"]
    return linkpred.lookup(B, ids[edges[:, 0]], ids[edges[:, 1]]).astype(float)


# MODEL INPUTS

def undirected(edges):
    """(2, 2E) edge index with both directions."""
    return torch.from_numpy(np.concatenate([edges, edges[:, ::-1]]).T.copy())


def triangle_edge_weight(edges, filled_tri, n):
    """1 + number of filled triangles containing each edge (GCN-tri)."""
    keys = edges[:, 0] * n + edges[:, 1]
    t = filled_tri
    tk = np.concatenate([t[:, 0] * n + t[:, 1], t[:, 0] * n + t[:, 2], t[:, 1] * n + t[:, 2]])
    return 1.0 + np.bincount(np.searchsorted(keys, tk), minlength=len(edges))


def inputs(model, edges, filled_tri, n, w_tri=1, strength=None):
    """Forward-pass inputs of one model (beyond the node features)."""
    if model == "MLP":
        return {}
    if model == "GCN":
        return {"edge_index": undirected(edges)}
    if model in ("GCN-tri", "GCN-str"):
        w = triangle_edge_weight(edges, filled_tri, n) if model == "GCN-tri" else np.log1p(strength)
        return {"edge_index": undirected(edges), "edge_weight": torch.from_numpy(np.concatenate([w, w]).astype(np.float32))}
    blocks = {"HGNN": [edges] + [filled_tri] * w_tri, "HGNN-edge": [edges],
              "HGNN-tri": [filled_tri, np.arange(n)[:, None]]}[model]
    return {"P": hypergraph_propagation(blocks, n)}


def hypergraph_propagation(blocks, n):
    """P = D^-1 H B^-1 H^T of the hypergraph convolution (HypergraphConv's propagation) as a sparse CSR
    tensor: H is the incidence of the hyperedges (blocks of arrays with one row per hyperedge, in
    order), D the node degrees (0 rows for isolated nodes) and B the hyperedge sizes."""
    rows = np.concatenate([h.ravel() for h in blocks])
    sizes = np.concatenate([np.full(len(h), h.shape[1]) for h in blocks])
    H = sp.csr_matrix((np.ones(len(rows)), (rows, np.repeat(np.arange(len(sizes)), sizes))), shape=(n, len(sizes)))
    d = np.asarray(H.sum(1)).ravel()
    P = (sp.diags(np.divide(1.0, d, out=np.zeros(n), where=d > 0)) @ H @ sp.diags(1.0 / sizes) @ H.T).tocsr()
    return torch.sparse_csr_tensor(P.indptr.astype(np.int64), P.indices.astype(np.int64), P.data.astype(np.float32), (n, n))


# MODELS

class HypergraphLayer(nn.Module):
    """One hypergraph convolution P (x Theta) + b (HypergraphConv without attention; glorot weights,
    zero bias as in PyG)."""

    def __init__(self, a, b):
        """Weights for a inputs and b outputs."""
        super().__init__()
        self.lin = Linear(a, b, bias=False, weight_initializer="glorot")
        self.bias = nn.Parameter(torch.zeros(b))

    def forward(self, x, P):
        """The layer's output for node features x and propagation matrix P."""
        return P @ self.lin(x) + self.bias


class Net(nn.Module):
    """Two layers of one kind (linear, GCNConv or hypergraph convolution), ReLU and dropout in between;
    with num_nodes, the input is a learnable embedding (one vector per node) instead of features."""

    def __init__(self, kind, d, out, dropout, num_nodes=None):
        """Layers for input width d and out classes."""
        super().__init__()
        layer = {"MLP": nn.Linear, "GCN": lambda a, b: GCNConv(a, b, cached=True), "HGNN": HypergraphLayer}[kind]
        self.emb = nn.Embedding(num_nodes, d) if num_nodes else None
        self.conv1, self.conv2 = layer(d, HIDDEN), layer(HIDDEN, out)
        self.kind, self.dropout = kind, dropout

    def layer(self, conv, h, inp):
        """One layer with the model's structural inputs."""
        if self.kind == "MLP":
            return conv(h)
        if self.kind == "GCN":
            return conv(h, inp["edge_index"], inp.get("edge_weight"))
        return conv(h, inp["P"])

    def forward(self, x, inp):
        """Logits of every node."""
        h = self.emb.weight if self.emb is not None else x
        h = F.dropout(F.relu(self.layer(self.conv1, h, inp)), p=self.dropout, training=self.training)
        return self.layer(self.conv2, h, inp)


def kind(model):
    """The layer type of a model name."""
    return "MLP" if model == "MLP" else "GCN" if model.startswith("GCN") else "HGNN"


# TRAINING

def macro_f1(pred, y, n_classes):
    """Macro-F1 over the classes present in y or pred (sklearn's default)."""
    tp = np.bincount(y[pred == y], minlength=n_classes)
    fp = np.bincount(pred[pred != y], minlength=n_classes)
    fn = np.bincount(y[pred != y], minlength=n_classes)
    present = (np.bincount(y, minlength=n_classes) + np.bincount(pred, minlength=n_classes)) > 0
    denom = 2 * tp + fp + fn
    return float(np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)[present].mean())


def fit(model, x, y, inp, tr, va, lr, dropout, seed, n_classes, monitor="acc", num_nodes=None, device="cpu", width=16):
    """One training run with early stopping on the validation score (correct count or macro-F1;
    strict improvement, patience 50, at most 300 epochs); the best epoch is restored. The model is
    built on the CPU from the seed and then moved to the device. Returns all-node logits and the
    validation score and loss of the best epoch."""
    torch.manual_seed(seed)
    net = Net(kind(model), width, n_classes, dropout, num_nodes).to(device)
    x, y = x.to(device), y.to(device)
    inp = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inp.items()}
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=5e-4)
    y_va = y[va].cpu().numpy()
    best, wait = (-1, np.inf, -1, None), 0
    for epoch in range(300):
        net.train()
        opt.zero_grad()
        F.cross_entropy(net(x, inp)[tr], y[tr]).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            out = net(x, inp)
        pred = out[va].argmax(1).cpu().numpy()
        score = int((pred == y_va).sum()) if monitor == "acc" else macro_f1(pred, y_va, n_classes)
        if score > best[0]:
            loss = F.cross_entropy(out[va], y[va]).item()
            best, wait = (score, loss, epoch, {k: v.detach().clone() for k, v in net.state_dict().items()}), 0
        else:
            wait += 1
            if wait >= 50:
                break
    net.load_state_dict(best[3])
    net.eval()
    with torch.no_grad():
        logits = net(x, inp).cpu()
    return {"logits": logits, "val_score": best[0], "val_loss": best[1], "best_epoch": best[2], "epochs_run": epoch + 1}


def grid(model):
    """The grid points of a model in selection order: lr, dropout, then w_tri (HGNN only)."""
    return [(lr, dp, w) for lr, dp in GRID for w in (W_TRI if model == "HGNN" else (1,))]


def select(runs):
    """Index of the selected run: highest validation score, then lower validation loss, then grid order."""
    return min(range(len(runs)), key=lambda i: (-runs[i]["val_score"], runs[i]["val_loss"], i))


# LABEL PROPAGATION

def graph_operator(edges, n):
    """S = D^-1/2 A D^-1/2 of the skeleton (isolated nodes get 0)."""
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                      shape=(n, n)).tocsr()
    d = np.asarray(A.sum(1)).ravel()
    dinv = np.divide(1.0, np.sqrt(d), out=np.zeros(n), where=d > 0)
    return sp.diags(dinv) @ A @ sp.diags(dinv)


def hypergraph_operator(edges, tri, n, w_tri):
    """Theta = Dv^-1/2 H W De^-1 H^T Dv^-1/2 on edges (weight 1) and filled triangles (weight w_tri)."""
    rows = np.r_[edges.ravel(), tri.ravel()]
    cols = np.r_[np.repeat(np.arange(len(edges)), 2), len(edges) + np.repeat(np.arange(len(tri)), 3)]
    H = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, len(edges) + len(tri)))
    w = np.r_[np.ones(len(edges)), np.full(len(tri), float(w_tri))]
    dv = H @ w
    Hs = sp.diags(np.divide(1.0, np.sqrt(dv), out=np.zeros(n), where=dv > 0)) @ H
    return Hs @ sp.diags(w / np.r_[np.full(len(edges), 2.0), np.full(len(tri), 3.0)]) @ Hs.T


def propagate(P, y, tr, n_classes, alpha):
    """Iterate F <- alpha P F + (1 - alpha) Y from F = Y (one-hot training labels) until the largest
    change is below 1e-6 or 1,000 iterations; rows that stay all-zero predict the majority training class."""
    Y = np.zeros((len(y), n_classes))
    Y[tr, y[tr]] = 1.0
    Fm = Y.copy()
    for _ in range(1000):
        new = alpha * (P @ Fm) + (1 - alpha) * Y
        done = np.abs(new - Fm).max() < 1e-6
        Fm = new
        if done:
            break
    pred = Fm.argmax(1)
    pred[~(Fm > 0).any(1)] = np.bincount(y[tr], minlength=n_classes).argmax()
    return pred
