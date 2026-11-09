"""Paths, the 12 datasets, and readers for the authors' data in data/raw/.

Two folders of the authors' PNAS repository are used:
- ScoreData/<dataset>: the filled k-sets behind the scores (size-k-unique-sorted.csv), the
  authors' closed k-sets (skeleton-size-k.csv) and labels.csv;
- LinkPredictionData/<dataset>: timestamped interactions (nverts.txt, simplices.txt, times.txt)
  and labels.csv, used for link prediction and every analysis over time.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "cache"
PNAS = ROOT / "data" / "raw" / "Higher-Order-Homophily-Simplicial-Complexes"
REPO_2022 = ROOT / "data" / "raw" / "SimplicialHomophily"

# The 12 datasets in scope, in the order of Table 1.
DATASETS = ["cont-village", "cont-hospital", "cont-workplace-13", "email-Enron", "cont-workplace-15",
            "cont-primary-school", "bills-senate", "cont-high-school", "bills-house", "hosp-DAWN",
            "coauth-dblp", "clicks-trivago"]

# The 10 datasets with timestamped interactions.
LP_DATASETS = ["cont-hospital", "cont-workplace-13", "email-Enron", "cont-workplace-15", "cont-primary-school",
               "bills-senate", "cont-high-school", "bills-house", "hosp-DAWN", "coauth-dblp"]

CONTACT = ["cont-hospital", "cont-workplace-13", "cont-workplace-15", "cont-primary-school", "cont-high-school"]


def read_labels(path):
    """A labels.csv (columns id, group_code) as a dict node id -> class code."""
    df = pd.read_csv(path)
    return dict(zip(df["id"].astype(int), df["group_code"].astype(int)))


def score_labels(dataset):
    """The labels behind the scores: ScoreData's, except email-Enron, whose published scores
    reproduce only with the 148-node link-prediction file (node 91 coded as a third class 2)."""
    folder = "LinkPredictionData" if dataset == "email-Enron" else "ScoreData"
    return read_labels(PNAS / folder / dataset / "labels.csv")


def lp_labels(dataset, aligned=False):
    """The labels used for link prediction. With aligned=True, coauth-dblp uses the 2022
    repository's labels, which line up with its link-prediction events."""
    if aligned:
        return read_labels(REPO_2022 / "LinkPrediction" / "data" / dataset / f"{dataset}-labels.csv")
    return read_labels(PNAS / "LinkPredictionData" / dataset / "labels.csv")


def read_ksets(path):
    """A node_1..node_k CSV as an (m, k) int array with each row sorted."""
    return np.sort(pd.read_csv(path).to_numpy(dtype=np.int64), axis=1)


def score_filled(dataset, k):
    """The filled k-sets of ScoreData: all k-subsets of the interactions with at most 8 nodes."""
    return read_ksets(PNAS / "ScoreData" / dataset / f"size-{k}-unique-sorted.csv")


def score_skeleton(dataset, k):
    """The authors' closed k-sets (skeleton-size-k.csv), to check ours against."""
    return read_ksets(PNAS / "ScoreData" / dataset / f"skeleton-size-{k}.csv")


def score_time_steps(dataset):
    """The "time steps" of Table 1: distinct times in ScoreData times.txt (coauth-dblp has none
    there, so its link-prediction times are counted); None without timestamps."""
    if dataset not in LP_DATASETS:
        return None
    path = PNAS / "ScoreData" / dataset / "times.txt"
    if dataset == "coauth-dblp":
        path = PNAS / "LinkPredictionData" / dataset / "times.txt"
    return len(set(path.read_text().split()))


def lp_events(dataset):
    """The timestamped interactions of a dataset: a list of node tuples and an array of times."""
    d = PNAS / "LinkPredictionData" / dataset
    nverts = pd.read_csv(d / "nverts.txt", header=None)[0].to_numpy()
    simplices = pd.read_csv(d / "simplices.txt", header=None)[0].to_numpy(dtype=np.int64)
    times = pd.read_csv(d / "times.txt", header=None)[0].to_numpy(dtype=float)
    ends = np.cumsum(nverts)
    return [tuple(simplices[e - n:e].tolist()) for n, e in zip(nverts, ends)], times
