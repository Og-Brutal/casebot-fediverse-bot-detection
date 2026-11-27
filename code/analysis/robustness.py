"""Robustness analyses (Stage 2 of the methodology).

  prevalence : re-weights the OOF test predictions to realistic bot prevalence
               (3.65% = base-paper crawl, 10%) by repeated sub-sampling of bots,
               reporting PR-AUC, bot-F1 and precision at 90% recall.
  lolo       : leave-one-language-out (train on all other languages, test on one).
  dedup      : removes exact duplicate rows and re-runs 5-fold CV.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from common.data import load, META  # noqa: E402
from common.metrics import evaluate  # noqa: E402
from run_experiments import APPROACHES, view, _subset  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
NAMES = ["LR", "RF", "Bot-DenseNet", "MLP", "BASE-XGB-full", "BASE-XGB-meta", "PROPOSED"]


def prec_at_recall(y, s, r=0.9):
    p, rc, _ = precision_recall_curve(y, s)
    return float(p[rc >= r].max())


def prevalence(y, draws=200, seed=0):
    rng = np.random.default_rng(seed)
    hum, bot = np.where(y == 0)[0], np.where(y == 1)[0]
    rows = []
    for pi in [0.0365, 0.10, 0.25, y.mean()]:
        nb = int(round(pi * len(hum) / (1 - pi)))
        for n in NAMES:
            f = os.path.join(RES, "cv", f"oof_{n}.npy")
            if not os.path.exists(f):
                continue
            S = np.load(f)
            vals = []
            for d in range(draws if pi < y.mean() else 1):
                r = d % S.shape[0]
                idx = np.r_[hum, rng.choice(bot, min(nb, len(bot)), replace=False)] if pi < y.mean() else np.arange(len(y))
                s, yy = S[r, idx, 1], y[idx]
                vals.append((average_precision_score(yy, s), f1_score(yy, s > 0.5), prec_at_recall(yy, s)))
            v = np.array(vals)
            rows.append(dict(prevalence=pi, approach=n, pr_auc=v[:, 0].mean(), pr_auc_sd=v[:, 0].std(),
                             f1_bot=v[:, 1].mean(), prec_at_r90=v[:, 2].mean()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "robust_prevalence.csv"), index=False)
    print(df.round(4).to_string())


def lolo(meta, note, post, y, names, min_bot=30, min_hum=30):
    lang = meta.language.fillna("unk").values
    rows = []
    elig = [l for l in pd.Series(lang).value_counts().index
            if ((lang == l) & (y == 1)).sum() >= min_bot and ((lang == l) & (y == 0)).sum() >= min_hum]
    for n in names:
        _, vname, fac = APPROACHES[n]
        X = view(vname)(meta, note, post)
        for l in elig:
            te, tr = np.where(lang == l)[0], np.where(lang != l)[0]
            pr = fac().fit(_subset(X, tr), y[tr]).predict_proba(_subset(X, te))
            m = evaluate(y[te], pr)
            rows.append(dict(approach=n, language=l, n_test=len(te), bot_share=y[te].mean(),
                             accuracy=m["accuracy"], f1_weighted=m["f1_weighted"], roc_auc=m["roc_auc"]))
            print(n, l, len(te), round(m["accuracy"], 4), round(m["roc_auc"], 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "robust_lolo.csv"), index=False)
    print(df.pivot(index="language", columns="approach", values="accuracy").round(4).to_string())


def dedup(meta, note, post, y, names):
    key = pd.util.hash_pandas_object(meta[META], index=False).values
    keep = ~pd.Series(key).duplicated().values
    meta, note, post, y = meta[keep].reset_index(drop=True), note[keep], post[keep], y[keep]
    print("kept", keep.sum(), "of", len(keep))
    rows = []
    for n in names:
        _, vname, fac = APPROACHES[n]
        X = view(vname)(meta, note, post)
        pr = np.zeros((len(y), 2))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(y, y):
            pr[te] = fac().fit(_subset(X, tr), y[tr]).predict_proba(_subset(X, te))
        m = evaluate(y, pr)
        rows.append(dict(approach=n, n=len(y), **{k: m[k] for k in ["accuracy", "f1_weighted", "roc_auc"]}))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "robust_dedup.csv"), index=False)


if __name__ == "__main__":
    what = sys.argv[1]
    meta, note, post = load(mmap=False)
    note, post = np.asarray(note), np.asarray(post)
    y = meta.bot.values.astype(int)
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else NAMES
    {"prevalence": lambda: prevalence(y),
     "lolo": lambda: lolo(meta, note, post, y, names),
     "dedup": lambda: dedup(meta, note, post, y, names)}[what]()
