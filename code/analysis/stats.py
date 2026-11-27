"""Summary statistics, significance tests and LaTeX tables from results/cv."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data import load  # noqa: E402
from common.metrics import mcnemar, corrected_resampled_ttest, bootstrap_ci  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper", "tables")

ORDER = ["LR", "RF", "Bot-DenseNet", "MLP", "BASE-XGB-full", "BASE-XGB-meta", "PROPOSED"]
LABEL = {"LR": "Logistic Regression", "RF": "Random Forest", "Bot-DenseNet": "Bot-DenseNet",
         "MLP": "MLP", "BASE-XGB-full": "XGBoost (base, full)",
         "BASE-XGB-meta": "XGBoost (base, metadata)", "PROPOSED": "\\textbf{CASE-Bot (ours)}"}
METRICS = ["accuracy", "f1_weighted", "f1_macro", "mcc", "roc_auc", "pr_auc", "log_loss", "ece"]


def summary(df):
    g = df.groupby("approach")[METRICS + ["fit_seconds", "ms_per_1000_pred"]]
    return g.mean(), g.std()


def significance(df, ref="BASE-XGB-meta", prop="PROPOSED", n=5105):
    out = []
    a = df[df.approach == prop].sort_values(["repeat", "fold"])
    for other in df.approach.unique():
        if other == prop:
            continue
        b = df[df.approach == other].sort_values(["repeat", "fold"])
        row = {"vs": other}
        for met in ["accuracy", "f1_weighted", "roc_auc", "log_loss"]:
            d = a[met].values - b[met].values
            t, p = corrected_resampled_ttest(d, n_train=int(n * 0.8), n_test=int(n * 0.2))
            row[f"d_{met}"], row[f"p_{met}"] = d.mean(), p
            row[f"wins_{met}"] = int((d > 0).sum() if met != "log_loss" else (d < 0).sum())
        out.append(row)
    return pd.DataFrame(out)


def mcnemar_table(y, names, prop="PROPOSED"):
    rows = []
    P = np.load(os.path.join(RES, "cv", f"oof_{prop}.npy"))
    for other in names:
        if other == prop:
            continue
        O = np.load(os.path.join(RES, "cv", f"oof_{other}.npy"))
        bs, cs, ps = [], [], []
        for r in range(P.shape[0]):
            b, c, p = mcnemar(y, O[r].argmax(1), P[r].argmax(1))
            bs.append(b); cs.append(c); ps.append(p)
        rows.append({"vs": other, "only_other_correct": np.mean(bs),
                     "only_proposed_correct": np.mean(cs), "p_median": np.median(ps),
                     "p_max": np.max(ps)})
    return pd.DataFrame(rows)


def latex_main(mean, std):
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"Approach & Acc. (\%) & F1$_w$ (\%) & MCC & ROC-AUC & PR-AUC & ECE \\", r"\midrule"]
    for k in ORDER:
        if k not in mean.index:
            continue
        m, s = mean.loc[k], std.loc[k]
        lines.append(f"{LABEL[k]} & {100*m.accuracy:.2f}$\\pm${100*s.accuracy:.2f} & "
                     f"{100*m.f1_weighted:.2f}$\\pm${100*s.f1_weighted:.2f} & {m.mcc:.3f} & "
                     f"{m.roc_auc:.4f} & {m.pr_auc:.4f} & {m.ece:.3f} \\\\")
        if k == "MLP":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


ABL = [("PROPOSED", "CASE-Bot (full)"), ("ABL-no-probes", "-- embedding/kNN probes"),
       ("ABL-no-language", "-- language indicators"), ("ABL-no-stacking", "-- stacking (single LightGBM)"),
       ("ABL-tuned-only", "tuned LightGBM, metadata only"), ("BASE-XGB-meta", "base XGBoost (Table 2)")]


def latex_ablation(mean, std):
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"Configuration & Acc. (\%) & ROC-AUC & Log-loss & ECE \\", r"\midrule"]
    for k, lab in ABL:
        if k in mean.index:
            m, s = mean.loc[k], std.loc[k]
            lines.append(f"{lab} & {100*m.accuracy:.2f}$\\pm${100*s.accuracy:.2f} & {m.roc_auc:.4f} & "
                         f"{m.log_loss:.4f} & {m.ece:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main():
    os.makedirs(TAB, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, "cv", "folds.csv"))
    m_, s_ = summary(df)
    with open(os.path.join(TAB, "ablation.tex"), "w") as fh:
        fh.write(latex_ablation(m_, s_))
    meta, _, _ = load()
    y = meta.bot.values.astype(int)
    mean, std = summary(df)
    print((mean[METRICS] * 1).round(4).to_string())
    with open(os.path.join(TAB, "main_results.tex"), "w") as fh:
        fh.write(latex_main(mean, std))
    sig = significance(df)
    print(sig.round(5).to_string())
    sig.to_csv(os.path.join(RES, "cv", "significance.csv"), index=False)
    mc = mcnemar_table(y, [a for a in ORDER if a in mean.index])
    print(mc.round(5).to_string())
    mc.to_csv(os.path.join(RES, "cv", "mcnemar.csv"), index=False)
    # pooled bootstrap CI of accuracy for repeat 0
    ci = {}
    for k in mean.index:
        P = np.load(os.path.join(RES, "cv", f"oof_{k}.npy"))[0].argmax(1)
        ci[k] = bootstrap_ci(y, P)
    pd.DataFrame(ci, index=["lo", "hi"]).T.to_csv(os.path.join(RES, "cv", "bootstrap_ci.csv"))
    mean.join(std, rsuffix="_sd").to_csv(os.path.join(RES, "cv", "summary.csv"))


if __name__ == "__main__":
    main()
