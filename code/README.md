# CASE-Bot — source code

Reproduction of *Bots into the Fediverse* (Moreno et al., SNAM 16:27, 2026), its
baselines, and the proposed **CASE-Bot** (Calibrated, Augmented, Stacked Ensemble).

## Layout

| Path | Role |
|---|---|
| `common/data.py` | Loads the Zenodo CSV, parses the two 768-d embeddings, caches them as `.npy` |
| `common/models.py` | **Base paper** (`xgboost_base`, Table 2 configuration) and **baselines** (`logistic_regression`, `random_forest`, `BotDenseNet`) |
| `run_experiments.py` | Registry of every approach (`APPROACHES`) and the two evaluation protocols. The MLP baseline is defined here too |
| `proposed/model.py` | **Proposed** CASE-Bot estimator (probes → heterogeneous learners → stacked meta-learner) |
| `proposed/features.py` | Feature builders used by CASE-Bot (language indicators) and by the exploration study |
| `common/metrics.py` | Shared metrics: accuracy, F1, MCC, ROC/PR-AUC, log-loss, ECE, Brier, McNemar, corrected *t*-test, bootstrap |
| `analysis/stats.py` | Summary tables, significance tests → `paper/tables/` |
| `analysis/tables.py` | All other LaTeX tables generated from `results/` |
| `analysis/figures.py` | Paper figures → `paper/figures/` |
| `analysis/robustness.py` | Prevalence shift, leave-one-language-out, de-duplication |
| `analysis/explain.py` | TreeSHAP explanations and the moderator triage policy |
| `cresci/` | Four-class Mastodon + Cresci-2017 experiment: feature rebuild, runner, fold merger |
| `exploration/` | Model-selection experiments. They use CV seeds **7–9** only, never the evaluation seeds 42–46 |

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt          # includes the CPU index for torch
```

## Data

Download `botsintothefediverse.csv` (127.1 MB, MD5 `de2faa691177bb1f45ad0c76f428a166`) from
Zenodo, DOI [10.5281/zenodo.17987595](https://doi.org/10.5281/zenodo.17987595), and save it as
`data/botsintothefediverse.csv`. Then run:

```bash
cd code && python -m common.data      # builds data/cache/ (about 1 min)
```

## Reproduce every number in the paper

Run these from `code/`:

```bash
python run_experiments.py --protocol paper --approaches all   # base paper's 80/20 split
python run_experiments.py --protocol cv    --approaches all   # main 5x5 repeated CV (~1.5 h on 12 cores)
python analysis/stats.py
python analysis/robustness.py prevalence
python analysis/robustness.py lolo  BASE-XGB-meta,PROPOSED,LR,RF,Bot-DenseNet
python analysis/robustness.py dedup BASE-XGB-meta,PROPOSED
python analysis/explain.py shap
python analysis/explain.py triage
python analysis/figures.py

# four-class experiment (needs data/cresci2017/cresci-2017.csv.zip, unzipped into
# data/cresci2017/raw/ together with the five inner zips used by cresci/build.py)
python -m cresci.build
python -m cresci.run_fourclass                                    # paper protocol, all approaches
python -m cresci.run_fourclass --posts-only                       # sensitivity run
python -m cresci.run_fourclass --repeats 5 --approaches BASE-XGB-meta,PROPOSED --out ../results/fourclass_5x5
python analysis/tables.py
```
Optional: `--fold k` runs a single fold (spread over machines; merge with `python -m cresci.merge_folds PROPOSED`).
Set `CASEBOT_THREADS` to limit threads per process.

All randomness is seeded. Every approach sees identical folds, identical preprocessing and the
same metric code. The software versions used are in `requirements.txt` and `results/cv/env.json`.
