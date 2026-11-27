"""Figures for the paper (PDF, vector) from saved out-of-fold predictions."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data import load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "cv")
FIG = os.path.join(ROOT, "paper", "figures")

ORDER = ["LR", "RF", "Bot-DenseNet", "MLP", "BASE-XGB-full", "BASE-XGB-meta", "PROPOSED"]
SHORT = {"LR": "LR", "RF": "RF", "Bot-DenseNet": "Bot-DenseNet", "MLP": "MLP",
         "BASE-XGB-full": "XGB-full\n(base)", "BASE-XGB-meta": "XGB-meta\n(base)",
         "PROPOSED": "CASE-Bot\n(ours)"}
COLOR = {"baseline": "#8c96a8", "base": "#4f7cac", "proposed": "#d1603d"}
CAT = {"LR": "baseline", "RF": "baseline", "Bot-DenseNet": "baseline", "MLP": "baseline",
       "BASE-XGB-full": "base", "BASE-XGB-meta": "base", "PROPOSED": "proposed"}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def accuracy_bars(df):
    names = [n for n in ORDER if n in df.approach.unique()]
    g = df.groupby("approach").accuracy
    mu, sd = g.mean()[names] * 100, g.std()[names] * 100
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.bar(range(len(names)), mu, yerr=sd, capsize=2,
           color=[COLOR[CAT[n]] for n in names], edgecolor="black", linewidth=0.4)
    for i, v in enumerate(mu):
        ax.text(i, v + sd.iloc[i] + 0.4, f"{v:.2f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(names)), [SHORT[n] for n in names], fontsize=6)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(max(0, mu.min() - 8), 100)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "accuracy_bars.pdf"))


def curves(y):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for n in ORDER:
        p = os.path.join(RES, f"oof_{n}.npy")
        if not os.path.exists(p):
            continue
        s = np.load(p)[0][:, 1]
        lw = 1.6 if n == "PROPOSED" else 0.9
        fpr, tpr, _ = roc_curve(y, s)
        axs[0].plot(fpr, tpr, lw=lw, label=SHORT[n].replace("\n", " "))
        pr, rc, _ = precision_recall_curve(y, s)
        axs[1].plot(rc, pr, lw=lw, label=SHORT[n].replace("\n", " "))
    axs[0].plot([0, 1], [0, 1], "k:", lw=0.6)
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axs[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall", ylim=(0.5, 1.01))
    axs[1].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "roc_pr.pdf"))


def reliability(y):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    bins = np.linspace(0, 1, 11)
    for n in ["Bot-DenseNet", "BASE-XGB-meta", "PROPOSED"]:
        p = os.path.join(RES, f"oof_{n}.npy")
        if not os.path.exists(p):
            continue
        s = np.load(p)[0][:, 1]
        idx = np.digitize(s, bins[1:-1])
        xs = [s[idx == b].mean() for b in range(10) if (idx == b).sum() > 10]
        ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() > 10]
        ax.plot(xs, ys, "o-", ms=3, lw=1, label=SHORT[n].replace("\n", " "))
    ax.plot([0, 1], [0, 1], "k:", lw=0.6)
    ax.set(xlabel="Predicted bot probability", ylabel="Observed bot frequency")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "reliability.pdf"))


def confusion(y):
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.7))
    for ax, n in zip(axs, ["BASE-XGB-meta", "PROPOSED"]):
        P = np.load(os.path.join(RES, f"oof_{n}.npy"))
        cm = np.mean([confusion_matrix(y, P[r].argmax(1)) for r in range(P.shape[0])], 0)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=7)
        ax.set_xticks([0, 1], ["Human", "Bot"])
        ax.set_yticks([0, 1], ["Human", "Bot"])
        ax.set_title(SHORT[n].replace("\n", " "), fontsize=7)
        ax.set_xlabel("Predicted", fontsize=6)
    axs[0].set_ylabel("True", fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "confusion.pdf"))


def main():
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, "folds.csv"))
    meta, _, _ = load()
    y = meta.bot.values.astype(int)
    accuracy_bars(df)
    curves(y)
    reliability(y)
    confusion(y)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
