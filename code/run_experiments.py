"""Main experiment runner. Every approach is evaluated on IDENTICAL splits.

Protocols
  paper  : single stratified 80/20 split, seed 42 (base paper Sec. 5.1-5.2 binary protocol)
  cv     : 5 x 5 repeated stratified K-fold (seeds 42..46) -- main protocol

Usage
  python run_experiments.py --protocol cv --approaches all
  python run_experiments.py --protocol paper --approaches BASE-XGB-meta,PROPOSED
Outputs go to ../results/<protocol>/ : per-fold metrics CSV + out-of-fold probabilities.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from common.data import load, META, USER_META, POST_META  # noqa: E402
from common.metrics import evaluate  # noqa: E402
from common import models as M  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


# --------------------------------------------------------------------------- #
# Approach registry: name -> (category, feature-view, estimator factory)
# feature views build a numpy matrix; 'raw' passes (meta, note, post) through.
# --------------------------------------------------------------------------- #
def view(name):
    def f(meta, note, post):
        if name == "meta":
            return meta[META].values.astype(np.float32)
        if name == "meta+note":
            return np.hstack([meta[META].values.astype(np.float32), note])
        if name == "meta+note+post":
            return np.hstack([meta[META].values.astype(np.float32), note, post])
        if name == "raw":
            return (meta, note, post)
        raise KeyError(name)
    return f


def _mlp():
    # Paper Sec. 5.3 compares an MLP; scikit-learn defaults with early stopping.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                                       max_iter=300, random_state=M.SEED))


def _proposed(learners=("lgbm@static", "lgbm", "catboost"), **kw):
    """Final CASE-Bot configuration, fixed after exploration on CV seeds 7-9
    (disjoint from the evaluation seeds 42-46): stacked {probe-free LightGBM,
    probe-augmented LightGBM, probe-augmented CatBoost} on metadata + language
    indicators + out-of-fold embedding/kNN probes."""
    from proposed.model import CaseBot, default_learners
    cfg = dict(use_behavioural=False, use_descriptors=False, use_pca=False,
               use_language=True, use_probes=True, stack=True)
    cfg.update(kw)

    def make():
        base = {}
        for i, name in enumerate(learners):
            key = name.split("@")[0]
            base[name] = default_learners(seed=i)[key]
        return CaseBot(learners=base, **cfg)
    return make


APPROACHES = {
    # ---- base paper (Moreno et al. 2026): XGBoost, Table 2 configuration
    "BASE-XGB-meta": ("base", "meta", lambda: M.xgboost_base(2)),
    "BASE-XGB-full": ("base", "meta+note+post", lambda: M.xgboost_base(2)),
    # ---- baselines used for comparison in the base paper (Table 2 / Table 5)
    "LR": ("baseline", "meta+note", M.logistic_regression),
    "RF": ("baseline", "meta+note", M.random_forest),
    "Bot-DenseNet": ("baseline", "meta+note", M.BotDenseNet),
    "MLP": ("baseline", "meta+note+post", _mlp),
    # ---- proposed
    "PROPOSED": ("proposed", "raw", _proposed()),
    # ---- ablations of the proposed method (one component removed at a time)
    "ABL-no-probes": ("ablation", "raw", _proposed(learners=("lgbm", "catboost"), use_probes=False)),
    "ABL-no-language": ("ablation", "raw", _proposed(use_language=False)),
    "ABL-no-stacking": ("ablation", "raw", _proposed(learners=("lgbm@static",), stack=False)),
    "ABL-tuned-only": ("ablation", "raw", _proposed(learners=("lgbm@static",), stack=False,
                                                    use_language=False, use_probes=False)),
}


def _subset(X, idx):
    if isinstance(X, tuple):
        meta, note, post = X
        return (meta.iloc[idx], note[idx], post[idx])
    return X[idx]


def splits(protocol, y):
    if protocol == "paper":
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
        yield 0, 0, tr, te
    elif protocol == "cv":
        for r, seed in enumerate(range(42, 47)):
            for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)):
                yield r, f, tr, te
    else:
        raise ValueError(protocol)


def run(protocol, names, meta, note, post, y, tag=""):
    out_dir = os.path.join(RESULTS, protocol + tag)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for name in names:
        cat, vname, factory = APPROACHES[name]
        X = view(vname)(meta, note, post)
        n_rep = 1 if protocol == "paper" else 5
        oof = np.zeros((n_rep, len(y), 2))
        for r, f, tr, te in splits(protocol, y):
            t0 = time.time()
            est = factory().fit(_subset(X, tr), y[tr])
            t_fit = time.time() - t0
            t0 = time.time()
            pr = est.predict_proba(_subset(X, te))
            ms_per_1000 = (time.time() - t0) / len(te) * 1000 * 1000  # ms per 1,000 accounts
            oof[r, te] = pr
            m = evaluate(y[te], pr)
            m.update(approach=name, category=cat, features=vname, repeat=r, fold=f,
                     fit_seconds=t_fit, ms_per_1000_pred=ms_per_1000)
            rows.append(m)
            print(f"[{protocol}] {name:14s} r{r} f{f} acc={m['accuracy']:.4f} "
                  f"f1w={m['f1_weighted']:.4f} auc={m['roc_auc']:.4f} ({t_fit:.1f}s)", flush=True)
        np.save(os.path.join(out_dir, f"oof_{name}.npy"), oof)
        df = pd.DataFrame(rows)
        path = os.path.join(out_dir, "folds.csv")
        if os.path.exists(path):
            old = pd.read_csv(path)
            old = old[~old.approach.isin(df.approach.unique())]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(path, index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="cv", choices=["cv", "paper"])
    ap.add_argument("--approaches", default="all")
    a = ap.parse_args()
    names = list(APPROACHES) if a.approaches == "all" else a.approaches.split(",")
    meta, note, post = load(mmap=False)
    y = meta["bot"].values.astype(int)
    run(a.protocol, names, meta, np.asarray(note), np.asarray(post), y)
    with open(os.path.join(RESULTS, a.protocol, "env.json"), "w") as fh:
        import platform, sklearn, xgboost, lightgbm, catboost, torch
        json.dump(dict(python=platform.python_version(), sklearn=sklearn.__version__,
                       xgboost=xgboost.__version__, lightgbm=lightgbm.__version__,
                       catboost=catboost.__version__, torch=torch.__version__,
                       cpu=platform.processor(), cores=os.cpu_count()), fh, indent=1)


if __name__ == "__main__":
    main()
