"""Four-class experiment (Mastodon + Cresci-2017), metadata-only setting of the
base paper (Table 7: accuracy 0.9729, F1 0.9739, 5-fold stratified CV).

Every approach sees the same 18 metadata features and identical folds.
CASE-Bot keeps its fixed configuration (no re-tuning on this task); the
embedding probes are unavailable here, so only the kNN metadata probe is used.

Usage (from code/):
  python -m cresci.run_fourclass                    # full data, 5-fold CV (paper protocol)
  python -m cresci.run_fourclass --posts-only       # sensitivity: users with >=1 post
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from common.data import META  # noqa: E402
from common.metrics import evaluate  # noqa: E402
from common import models as M  # noqa: E402
from proposed.model import CaseBot, default_learners  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "cache", "fourclass.parquet")
CLASSES = ["human", "mastodon_bot", "social_bot", "spam_bot"]


class CaseBotMeta(CaseBot):
    """CASE-Bot with the metadata kNN probe only (no embeddings exist for Cresci)."""

    def _probe_inputs(self, meta, note, post):
        return {"meta": np.log1p(np.clip(meta[META].values.astype(np.float32), 0, None))}


def _casebot():
    base = {"lgbm@static": default_learners(0, 4)["lgbm"],
            "lgbm": default_learners(1, 4)["lgbm"],
            "catboost": default_learners(2, 4)["catboost"]}
    return CaseBotMeta(learners=base, use_behavioural=False, use_descriptors=False,
                       use_pca=False, use_language=False, use_probes=True, stack=True)


def _mlp():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                                       max_iter=300, random_state=M.SEED))


APPROACHES = {
    "LR": M.logistic_regression,
    "RF": M.random_forest,
    "Bot-DenseNet": M.BotDenseNet,
    "MLP": _mlp,
    "BASE-XGB-meta": lambda: M.xgboost_base(4),
    "PROPOSED": _casebot,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posts-only", action="store_true")
    ap.add_argument("--approaches", default="all")
    ap.add_argument("--repeats", type=int, default=1,
                    help="1 = the base paper's single 5-fold CV (seed 42); 5 = seeds 42..46")
    ap.add_argument("--fold", type=int, default=None,
                    help="run only this fold (0-4) of repeat 0 and save a part file; "
                         "used to spread the work over several machines (see KAGGLE.md)")
    ap.add_argument("--data", default=DATA, help="path to fourclass.parquet")
    ap.add_argument("--out", default=None, help="output directory")
    a = ap.parse_args()
    df = pd.read_parquet(a.data)
    if a.posts_only:
        df = df[df.has_posts == 1].reset_index(drop=True)
    y = df.cls.values.astype(int)
    X = df[META].astype(np.float32).values
    out = a.out or os.path.join(ROOT, "results", "fourclass_postsonly" if a.posts_only else "fourclass")
    os.makedirs(out, exist_ok=True)
    print("n =", len(y), "class counts:", np.bincount(y).tolist(), flush=True)
    names = list(APPROACHES) if a.approaches == "all" else a.approaches.split(",")
    rows = []
    for name in names:
        oof = np.zeros((a.repeats, len(y), 4))
        for r, seed in enumerate(range(42, 42 + a.repeats)):
            for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
                if a.fold is not None and (r != 0 or f != a.fold):
                    continue
                est = APPROACHES[name]()
                t0 = time.time()
                if name == "PROPOSED":
                    est.fit((df.iloc[tr], None, None), y[tr])
                    t_fit = time.time() - t0
                    t0 = time.time()
                    pr = est.predict_proba((df.iloc[te], None, None))
                else:
                    est.fit(X[tr], y[tr])
                    t_fit = time.time() - t0
                    t0 = time.time()
                    pr = est.predict_proba(X[te])
                ms = (time.time() - t0) / len(te) * 1e6
                oof[r, te] = pr
                m = evaluate(y[te], pr)
                m.update(approach=name, repeat=r, fold=f, fit_seconds=t_fit, ms_per_1000_pred=ms)
                rows.append(m)
                print(f"[4c] {name:13s} r{r} f{f} acc={m['accuracy']:.4f} f1w={m['f1_weighted']:.4f} "
                      f"({t_fit:.1f}s)", flush=True)
                if a.fold is not None:
                    tag = f"{'postsonly_' if a.posts_only else ''}{name}_f{f}"
                    np.savez(os.path.join(out, f"part_{tag}.npz"), te=te, proba=pr)
                    pd.DataFrame([m]).to_csv(os.path.join(out, f"part_{tag}.csv"), index=False)
        if a.fold is not None:
            continue
        np.save(os.path.join(out, f"oof_{name}.npy"), oof)
        res = pd.DataFrame(rows)
        p = os.path.join(out, "folds.csv")
        if os.path.exists(p):
            old = pd.read_csv(p)
            res = pd.concat([old[~old.approach.isin(res.approach.unique())], res], ignore_index=True)
        res.to_csv(p, index=False)
    np.save(os.path.join(out, "y.npy"), y)
    np.save(os.path.join(out, "source.npy"), df.source.values.astype(str))


if __name__ == "__main__":
    main()
