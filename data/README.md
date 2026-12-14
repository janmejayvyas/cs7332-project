# Data

All data come from the authors' two public repositories, linked as git submodules in `data/raw/`
and not copied into this repository.

| submodule | commit | used for |
|---|---|---|
| [`data/raw/Higher-Order-Homophily-Simplicial-Complexes`](https://github.com/arnabsarker/Higher-Order-Homophily-Simplicial-Complexes) (PNAS 2024) | `e0ce2543eb106f28862b58e980a39c3b17ab075d` | `ScoreData/` (filled and closed k-sets, labels), `LinkPredictionData/` (timestamped interactions), `Results/` (published scores and link-prediction results) |
| [`data/raw/SimplicialHomophily`](https://github.com/arnabsarker/SimplicialHomophily) (2022) | `0f7bd0005b05b186f99deed376b0e0457128eda9` | coauth-dblp labels that line up with its events (`LinkPrediction/data/`) |

Fetch them with `git clone --recursive`, or in an existing clone with `git submodule update --init`
(`scripts/download_data.py` does this and asserts the two commits).

## Datasets

The 12 datasets analysed: cont-village, cont-hospital, cont-workplace-13, cont-workplace-15,
cont-primary-school, cont-high-school, email-Enron, bills-senate, bills-house, hosp-DAWN,
coauth-dblp and clicks-trivago.

The four soc-* datasets of the paper (soc-flickr, soc-livejournal, soc-orkut, soc-youtube) were never
released: neither repository contains them, only their published scores in
`Results/homophily_results.csv`. The authors' note in
`data/raw/Higher-Order-Homophily-Simplicial-Complexes/ScoreData/README.md` says to contact the
corresponding author for access ("Please reach out to corresponding author for access to these data").
The soc-* datasets are therefore out of scope; Figs. 2 and 4 use their published rows only.

## License

Neither repository has a license file, so the data are linked at a pinned commit, not copied or
redistributed here. Rights remain with the authors and with the original sources of each dataset
(cited in the paper and in the repositories' READMEs).

## Cache

`data/cache/` (git-ignored) holds finished units of work so an interrupted run resumes; delete it for a run from scratch.
