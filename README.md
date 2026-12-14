# Can simplicial homophily be trusted?

A CS7332 class project reproducing and stress-testing Sarker, Northrup & Jadbabaie (2024),
"Higher-order homophily on simplicial complexes", *PNAS* 121(12): e2315931121.

**Homophily** is the tendency of similar people to interact. The paper measures it in *groups*: the
**simplicial score** s^S_k compares the share of k-person groups whose members all share a class with
the same share among the groups that *could* have formed given the smaller interactions (k-sets all of
whose (k−1)-subsets interacted). A score above 1 reads as homophily. We ask whether the score can be
trusted, and for what: are its values **real** (distinguishable from chance), **stable** (a property
of the system rather than of the observation), **specific** (about class rather than tie strength) and
**useful** (does it tell you where group structure helps prediction)?

**In short: the paper's idea is sound and reproduces exactly, but its evidence is overstated.** Every
number we checked comes out of the public data with independent code
([replication notebook](notebooks/replication.ipynb)): Table 1 (120 of 120 values), all 552 published
scores, Figs. 2, 4 and 5, Propositions 1-2 in simulation, and 46 of 48 link-prediction values. But
only 11 of the 72 scores are distinguishable from chance, their sizes depend on how the data were
observed, and two statements of the paper do not hold.

## Setup and running

```bash
git clone --recursive https://github.com/janmejayvyas/cs7332-project.git   # --recursive fetches the authors' data
cd cs7332-project
conda env create -f environment.yml      # Python 3.11, numpy, pandas, scikit-learn, torch, torch-geometric
conda activate cs7332
pip install -e .                         # makes the homophily package importable
python -m ipykernel install --user --name cs7332    # the notebooks run in this kernel
./run_all.sh                             # downloads the data, runs every analysis, the notebooks and the tests
```

- **Data.** The authors' two repositories are git submodules in `data/raw/`, pinned to commits
  (about 600 MB; see [data/README.md](data/README.md)); all data, including the authors' published
  results, come from there. If you cloned without `--recursive`, `scripts/download_data.py` runs
  `git submodule update --init` and checks the commits.
- **Run time.** About 70 minutes on 32 cores and one A100 GPU: `stability.py` 22 minutes (mostly the
  cutoff analysis), `graph_learning.py` about 20 (7 of them on the GPU, for bills-house and
  coauth-dblp), `robustness.py` 18, `simulations.py` 5, everything else under 2 minutes each. Only
  graph learning needs the GPU. Units of work are cached in `data/cache/`, so an interrupted run
  resumes; delete `data/cache/` for a run from scratch.
- **Determinism.** Every random stream is seeded and CPU jobs use one thread per process, so CPU results
  are bit-identical on a rerun. On the GPU (the hypergraph models on bills-house and coauth-dblp) the
  sparse matrix product is not bit-reproducible even in PyTorch's deterministic mode: validation losses
  vary in their last digits between runs, while the selected models and every reported score were
  identical in our reruns.

## Results

### Real: are the scores distinguishable from chance? ([robustness notebook](notebooks/robustness.ipynb))

For each of the 72 scores (12 datasets × sizes 3-8) we shuffle the class labels 1,000 times, compute a
node-jackknife interval and the attainable range given the counts, and apply verdict rules.
- **11 of 72 are distinguishable from chance** (size 3 in nine datasets; size 4 in cont-hospital and
  bills-senate). **42 are constrained by counts**: at sizes 6-8 nearly every candidate is filled, so
  every computable score there is pinned near 1. 13 are not distinguishable, 6 not computable.
- Reading any score ≠ 1 as homophily, as the paper does, gives **80% false alarms** in the paper's
  model without an effect; the verdict rules give 0.08%. Fisher's exact test rejects 46% of pure-noise
  size-3 tests on real structures, because it treats overlapping groups as independent. On the
  contact networks the label shuffle rejects 7-8% of pure-noise tests at sizes 3 and 4 (125 tests
  each, so within Monte Carlo error of the nominal 5%).
- At size 2, cont-hospital's pairwise anti-homophily (0.915), half of the paper's Fig. 5 example, is
  not distinguishable (p = 0.066).
- The log odds ratio log r is the log of [odds same-class among filled] / [odds same-class among all
  candidates]. For clicks-trivago size 3, log r = −0.50 [−0.54, −0.46] (jackknife interval, a measure of
  precision; bounded below at −0.59 by the counts), but the label shuffle can't distinguish it from
  chance (p = 0.64). Given the counts, s^S and log r are monotone functions of the same quantity, so
  the scale changes appearance, not evidence. The verdict stays "constrained".

### Stable: a property of the system, or of the observation? ([stability notebook](notebooks/stability.ipynb))

We rebuild the complexes of the seven datasets whose timestamped files reproduce the scored data
exactly, in time windows and with different cutoffs on interaction size.
- **The direction mostly holds**: every size-3 score keeps its side of 1 in at least three of four
  disjoint windows (all four in seven of nine, the two bills included), and every contact network and hosp-DAWN stays above 1
  at every cutoff. At size 4, cont-primary-school reverses: 1.22 overall, 0.83-0.86 in every window.
- **The magnitude does not**: s^S_3 grows with the length of the recording in four contact networks
  (cont-high-school 1.47 at 20% of the time span, 4.59 at 100%), mostly because the baseline falls as
  the contact graph fills in. Without the paper's 8-node cutoff, cont-primary-school falls from 3.96 to
  1.30 and both workplace networks lose their size-3 verdict. Verdicts change in both directions:
  cont-workplace-15's size 4 becomes distinguishable (0.84) without a cutoff, and cont-primary-school's
  size 4 at cutoffs 10 and 12 (1.51, 1.62 against 1.22). Without a cutoff five cells are infeasible
  (sizes 4-5 of cont-high-school and cont-primary-school, size 5 of cont-workplace-15).

### Specific: about class, or about tie strength? ([tie-strength notebook](notebooks/tie_strength.ipynb))

- In the paper's model the score is specific to the group level: pairwise homophily alone gives
  s^H_3 = 3.57 but s^S_3 = 1.00 (Prop. 1).
- In real data, triangles fill more often when their pairs meet often, and same-class pairs meet more.
  Holding tie strength fixed (Mantel-Haenszel within strength deciles), **part but not all** of the
  same-class effect remains in all five contact networks: 0.37-0.77 of the log odds ratio with the
  weakest external tie, 0.42-0.85 with the mean external tie. The method passes 3 of 4 synthetic
  checks: the first planned check, on 100 graphs, missed the fourth (88% against a 90% gate), and the
  1,000-graph check (94%) was added after that miss.

### Useful: does the score tell you where groups help prediction? ([graph-learning notebook](notebooks/graph_learning.ipynb))

- **Fig. 6 reproduces, but is carried by group size**: r = 0.416 between |log s^S_k| and the
  link-prediction gain from labels, but both fall with group size k. Within size, r = 0.30, −0.20, 0.34
  (k = 3, 4, 5; p = 0.40, 0.67, 0.50); given size, r = 0.24 (p = 0.30); on dataset means, r = 0.27
  (p = 0.45, n = 10); a bootstrap over datasets puts the pooled r in [0.14, 0.77]. Also Spearman
  p = 0.14, Kendall p = 0.17, and r = 0.24 without one of 23 cells.
- In node classification, triangles help a lot on the three densest contact networks (HGNN − HGNN-edge = 0.32-0.69
  macro-F1), but **tie-strength edge weights recover the same gain** (recovery 0.9-2.0). In synthetic
  data where only triangle homophily varies, its effect (≤ 0.02 accuracy) is small next to the choice
  of architecture (±0.09).
- Across datasets the gains correlate about equally with s^S_3 and s^H_3 (0.88 and 0.93); with 8
  datasets the two can't be told apart.
- Limitation: HGNN is tuned over twice as many settings as the other models (8 against 4, its triangle
  weight included).

## Claims

From `results/claims.csv` (written by `scripts/claims.py`).

| id | the paper's statement | our verdict | key number |
|---|---|---|---|
| C1 | The data are as described in Table 1 | confirmed | Table 1 values equal: 120 of 120 |
| C2 | The published homophily scores are correctly computed from the data (Eqs. 1-4) | confirmed | s^S_k and s^H_k (k = 2-8) equal the authors' file: 552 of 552 |
| C3 | Hypergraph homophily is largely explained by dyadic homophily (Fig. 2) | confirmed | R² (sizes 3-6) 0.795/0.656/0.568/0.489 on the published 16, 0.838/0.704/0.637/0.587 on our 12 |
| C4a | Simplicial scores are not significantly correlated with the dyadic score or across consecutive sizes, all four panels (Fig. 4) | refuted | 5 → 6: r = 0.74 (p = 0.0010); 2 → 3, 3 → 4, 4 → 5: r = −0.03, 0.10, −0.39 (p = 0.90, 0.72, 0.14) |
| C4b | The 5 → 6 panel is not significant even when outliers are removed (Fig. 4) | confirmed | without cont-primary-school: r = 0.39 (p = 0.15); 7 of 12 scores constrained by counts at size 5, 12 of 12 at size 6 |
| C5a | Triadic anti-homophily in clicks-trivago (Section 2.3) | constrained | s^S_3 = 0.988 in [0.985, 1.019]; log r = −0.50 [−0.54, −0.46] (jackknife interval, a measure of precision; bounded below at −0.59 by the counts), but the label shuffle can't distinguish it from chance (p = 0.64); s^S and log r are monotone functions of the same quantity, so the scale changes appearance, not evidence |
| C5b | Triadic anti-homophily in email-Enron (Section 2.3) | not distinguishable | s^S_3 = 0.982, q = 1.00 |
| C5c | Triadic anti-homophily in coauth-dblp (Section 2.3) | confirmed (provisional) | s^S_3 = 0.991, q = 0.0117, jackknife [0.986, 0.996] |
| C5d | Triadic anti-homophily in soc-flickr (Section 2.3) | not tested | The 2022 version of this dataset (10 groups, different construction) gave 1.65–1.88; the PNAS version cannot be checked |
| C6a | cont-hospital: dyadic anti-homophily (Fig. 5) | not distinguishable | s_2 = 0.915, shuffle p = 0.066 (q = 0.066), jackknife [0.769, 1.062] around the null mean 0.999; Fisher p = 0.006 |
| C6b | cont-hospital: homophily at sizes 3-4 (Fig. 5) | confirmed | s^S_3 = 1.856, s^S_4 = 1.284, q = 0.0117; on the same side in 4 of 4 windows |
| C7a | Prop. 1: the hypergraph score errs in both directions (SI) | confirmed | Type I: s^H_3 = 3.573, s^S_3 = 1.000; Type II: s^H_3 = 1.003, s^S_3 = 1.753 |
| C7b | Prop. 2: the simplicial score exceeds 1 exactly when there is higher-order homophily (SI) | confirmed (provisional) | correct sign in 22 of 22 non-null cells |
| C8a | Simplicial homophily predicts the gain from node labels in higher-order link prediction, r = 0.415 (Fig. 6) | reproduces, but is carried by group size | Pearson r = 0.416 (p = 0.048), against 0.053 (p = 0.81) for s^H; given group size r = 0.24 (p = 0.30) |
| C8b | The Fig. 6 effect holds when removing outliers and under Spearman and Kendall correlation | refuted | main reason, group size: \|log s^S_k\| and the gain both fall with k; within size 3, 4, 5 r = 0.30, −0.20, 0.34 (p = 0.40, 0.67, 0.50); given size r = 0.24 (p = 0.30); dataset means r = 0.27 (p = 0.45, n = 10); cluster bootstrap over datasets for the pooled r: [0.14, 0.77]; also Spearman p = 0.14, Kendall p = 0.17; without cont-high-school k = 3: r = 0.24 (p = 0.29) |
| C9 | With pairwise homophily, the hypergraph score on triangles exceeds the simplicial score (Section 2.3) | confirmed | holds in 15 of 15 (published) and 11 of 11 (ours) |

Provisional: coauth-dblp has no timestamped data for a stability check (C5c), and Prop. 2 is tested
only in the paper's own model, where groups form size by size (C7b).

## Five recommendations for using the measure

1. **Test it, don't read it.** Compare a score with a label shuffle and give a node-jackknife interval
   (conservative: about 1.8× the actual spread in simulation);
   never read "score ≠ 1" as homophily, and don't use Fisher's exact test, which ignores that groups
   share people.
2. **Check the attainable range first.** When nearly all candidates are filled (here at sizes ≥ 5), or
   nearly all are same-class, the score cannot leave the neighbourhood of 1; report the range.
3. **Compare datasets at equal observation.** The score's size depends on the length of the recording
   and on the cutoff for large interactions; compare directions, or scores computed on equal windows
   and cutoffs, not raw magnitudes.
4. **Separate class from tie strength.** Stratify the candidates by how often their pairs meet before
   attributing a group effect to class.
5. **Don't use it to choose models.** It does not predict where group structure helps (link or node
   prediction) better than the hypergraph score; test the group structure itself, against a
   tie-strength baseline.

## Known differences from the paper

- **Scope:** 12 of the 16 datasets; the four soc-* complexes are not in the authors' repositories, so Figs. 2 and 4 and
  claim C9 use their published rows only, and soc-flickr's claim is not tested.
- **cont-hospital link prediction at size 5:** our relative AUC-PR differs from the authors' by 0.022
  and 0.003; the fit (86 candidates, 6 positives, 26 features, no regularisation) is near-separable.
- **email-Enron:** the published scores reproduce only with the 148-node link-prediction label file
  (node 91 as a third class); Table 1 takes its 148 nodes from that file and its 2 classes from the
  147-node one.
- **Hypergraph baseline:** the published s^H uses the labelled nodes that appear in some k-set (the
  authors' code), not all labelled nodes as in Eq. 1; `homophily_results_paper_baseline.csv` has the
  Eq. 1 version.
- **Bills:** the scored data and the timestamped files differ in node ids, party codes and events; the
  timestamped rebuild is 1.5-1.8% off, so the bills are left out of the stability evidence.
- **coauth-dblp:** its PNAS label file does not line up with its timestamped events (the 2022
  repository's labels do, and are used as a check), and those events rebuild only 64-75% of the scored
  complex.
- **cont-village** is the Kenyan household contact study, not the Malawi village data the paper cites;
  its node ids collide across households, so it is left out of node classification.

## Repository layout

```
README.md, environment.yml, pyproject.toml, run_all.sh
homophily/      the package
  data.py         paths, the 12 datasets, readers for the authors' files
  scores.py       complexes (filled and closed k-sets) and the scores of Eqs. 1-4, bounds, odds ratio
  stats.py        label shuffle, Fisher's test, node jackknife, BH q-values, verdict rules
  ssbm.py         the simplicial stochastic block model and Props. 1-2
  linkpred.py     the authors' link-prediction task (Fig. 6)
  strength.py     tie strength: co-occurrence counts, strata, Mantel-Haenszel, synthetic scenarios
  gnn.py          node classification: synthetic complexes, models, training, label propagation
scripts/        one script per topic, each writing results/<topic>/
  download_data.py  replication.py  simulations.py  robustness.py  stability.py
  tie_strength.py   graph_learning.py  claims.py  figures.py
  slide_figures.py  slide_style.py   presentation figures from the result CSVs (not part of run_all.sh)
notebooks/      replication, robustness, stability, tie_strength, graph_learning
results/        the result CSVs per topic, claims.csv, env.txt and figures/ (figures/slides/: presentation figures and captions.md)
data/           raw/ the authors' two repositories as submodules, cache/ cached units of work; see data/README.md
tests/          scores on a toy complex, closed sets, bounds, odds ratio, p-values, jackknife, verdicts
```
