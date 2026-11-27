"""Stage 4: SHAP explanations and uncertainty-aware moderator triage.

shap    : fits the proposed model on a stratified 80% split, computes exact TreeSHAP
          for the LightGBM level-0 learner on the 20% test split; writes global
          importance figure, a local top-5 explanation table, and explanation
          stability (Spearman rank correlation of mean|SHAP| across 5 seeds).
triage  : three-way policy (auto-bot / auto-human / human review) on the proposed
          model's out-of-fold probabilities. Thresholds are chosen on one half of the
          accounts and evaluated on the other (2-fold cross-fitting, both directions,
          5 repeats) so the reported numbers are not tuned on the evaluation data.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from common.data import load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})


def _final_model(seed=0):
    from run_experiments import APPROACHES
    m = APPROACHES["PROPOSED"][2]()
    m.seed = seed
    return m


def shap_analysis():
    meta, note, post = load(mmap=False)
    note, post = np.asarray(note), np.asarray(post)
    y = meta.bot.values.astype(int)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
    imps = []
    for seed in range(5):
        mod = _final_model(seed).fit((meta.iloc[tr], note[tr], post[tr]), y[tr])
        X = mod._features(meta.iloc[te], note[te], post[te])
        name = [k for k in mod.level0_ if k.startswith("l") and not k.endswith("@static")][0]
        lgbm = mod.level0_[name]
        contrib = lgbm.predict(mod._cols(name, X), pred_contrib=True)  # exact TreeSHAP
        phi = contrib[:, :-1]
        imps.append(np.abs(phi).mean(0))
        if seed == 0:
            fn = np.array(mod.feature_names_)[: phi.shape[1]]
            phi0, X0, base0 = phi, mod._cols(name, X), contrib[0, -1]
            proba0 = mod.predict_proba((meta.iloc[te], note[te], post[te]))[:, 1]
    imps = np.array(imps)
    rho = [spearmanr(imps[0], imps[i]).correlation for i in range(1, 5)]
    order = np.argsort(-imps.mean(0))[:15]
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.barh(range(15)[::-1], imps.mean(0)[order], xerr=imps.std(0)[order], color="#d1603d",
            edgecolor="black", linewidth=0.4, capsize=1.5)
    ax.set_yticks(range(15)[::-1], fn[order], fontsize=6)
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "shap_global.pdf"))
    # beeswarm-style dot plot for top 10
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    top = order[:10]
    for r, j in enumerate(top[::-1]):
        v = X0[:, j]
        q = (pd.Series(v).rank(pct=True)).values
        ax.scatter(phi0[:, j], np.full(len(v), r) + np.random.default_rng(0).normal(0, 0.08, len(v)),
                   c=q, cmap="coolwarm", s=1.5, alpha=0.6)
    ax.set_yticks(range(10), fn[top[::-1]], fontsize=6)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("SHAP value (impact on bot log-odds)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "shap_beeswarm.pdf"))
    # local explanation cards for 3 flagged accounts with different confidence
    cards = []
    for target in [0.99, 0.80, 0.60]:
        i = int(np.argmin(np.abs(proba0 - target)))
        top5 = np.argsort(-np.abs(phi0[i]))[:5]
        cards.append(dict(account=int(te[i]), p_bot=round(float(proba0[i]), 3), true_label=int(y[te][i]),
                          reasons="; ".join(f"{fn[j]}={X0[i, j]:.3g} ({phi0[i, j]:+.2f})" for j in top5)))
    pd.DataFrame(cards).to_csv(os.path.join(RES, "shap_local_cards.csv"), index=False)
    pd.DataFrame({"feature": fn[order], "mean_abs_shap": imps.mean(0)[order],
                  "sd": imps.std(0)[order]}).to_csv(os.path.join(RES, "shap_global.csv"), index=False)
    print("SHAP stability rho:", np.round(rho, 3), "mean", np.mean(rho).round(3))
    print(pd.DataFrame(cards).to_string())
    with open(os.path.join(RES, "shap_stability.txt"), "w") as fh:
        fh.write(f"spearman_rho_vs_seed0 {rho} mean {np.mean(rho)}\n")


def _choose(p, y, target):
    """Widest auto-decision region whose accuracy on (p, y) >= target."""
    best = (0.5, 0.5, 0.0)
    for lo in np.linspace(0.0, 0.5, 51):
        for hi in np.linspace(0.5, 1.0, 51):
            auto = (p <= lo) | (p >= hi)
            if auto.sum() < 50:
                continue
            acc = ((p[auto] >= 0.5) == y[auto]).mean()
            if acc >= target and auto.mean() > best[2]:
                best = (lo, hi, auto.mean())
    return best[:2]


def triage(target=0.99):
    meta, _, _ = load()
    y = meta.bot.values.astype(int)
    rows = []
    for name in ["BASE-XGB-meta", "PROPOSED"]:
        S = np.load(os.path.join(RES, "cv", f"oof_{name}.npy"))
        for r in range(S.shape[0]):
            p = S[r, :, 1]
            for a, b in StratifiedKFold(2, shuffle=True, random_state=r).split(y, y):
                lo, hi = _choose(p[a], y[a], target)
                pb, yb = p[b], y[b]
                auto = (pb <= lo) | (pb >= hi)
                pred = (pb >= 0.5).astype(int)
                fp_auto = int(((pred == 1) & (yb == 0) & auto).sum())
                fp_single = int(((pred == 1) & (yb == 0)).sum())
                rows.append(dict(approach=name, repeat=r, lo=lo, hi=hi, coverage=auto.mean(),
                                 review_rate=1 - auto.mean(), auto_accuracy=(pred[auto] == yb[auto]).mean(),
                                 single_threshold_accuracy=(pred == yb).mean(),
                                 fp_auto=fp_auto, fp_single=fp_single, n=len(yb)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "triage.csv"), index=False)
    print(df.groupby("approach")[["coverage", "review_rate", "auto_accuracy",
                                  "single_threshold_accuracy", "fp_auto", "fp_single"]].mean().round(4))


if __name__ == "__main__":
    {"shap": shap_analysis, "triage": triage}[sys.argv[1]]()
