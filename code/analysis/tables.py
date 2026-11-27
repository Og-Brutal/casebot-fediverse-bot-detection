"""Generate the remaining LaTeX tables directly from result files
(no number in the paper is typed by hand)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper", "tables")
NAME = {"LR": "Logistic Regression", "RF": "Random Forest", "Bot-DenseNet": "Bot-DenseNet",
        "MLP": "MLP", "BASE-XGB-full": "XGBoost, full (base)", "BASE-XGB-meta": "XGBoost, metadata (base)",
        "PROPOSED": "CASE-Bot (ours)", "ABL-no-probes": "CASE-Bot w/o probes",
        "ABL-no-language": "CASE-Bot w/o language", "ABL-no-stacking": "CASE-Bot w/o stacking",
        "ABL-tuned-only": "tuned LightGBM (meta)"}
MAIN = ["LR", "RF", "Bot-DenseNet", "MLP", "BASE-XGB-full", "BASE-XGB-meta", "PROPOSED"]
REPORTED = {"LR": 0.89, "RF": 0.86, "Bot-DenseNet": 0.68}  # base paper Table 5 (44k set, F1_w)


def _w(name, body):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write(body)


def paper_protocol():
    df = pd.read_csv(os.path.join(RES, "paper", "folds.csv")).set_index("approach")
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Approach & Acc. & Prec$_w$ & Rec$_w$ & F1$_w$ & Reported F1$_w$ \\", r"\midrule"]
    for k in MAIN:
        if k in df.index:
            r = df.loc[k]
            rep = f"{REPORTED[k]:.2f}" if k in REPORTED else "--"
            L.append(f"{NAME[k]} & {r.accuracy:.4f} & {r.precision_weighted:.4f} & {r.recall_weighted:.4f} & "
                     f"{r.f1_weighted:.4f} & {rep} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    _w("paper_protocol.tex", "\n".join(L))


def _p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def significance():
    s = pd.read_csv(os.path.join(RES, "cv", "significance.csv")).set_index("vs")
    mc = pd.read_csv(os.path.join(RES, "cv", "mcnemar.csv")).set_index("vs")
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Paired comparison of CASE-Bot against each approach: mean difference over 25 folds, "
         r"Nadeau--Bengio corrected $t$-test $p$, folds won, and McNemar's exact test (median $p$ over repeats).}",
         r"\label{tab:sig}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"vs. & $\Delta$Acc (pp) & $p_{t}$ & wins/25 & $\Delta$AUC & $p_{\text{McN}}$ \\", r"\midrule"]
    for k in MAIN[:-1]:
        if k in s.index:
            r = s.loc[k]
            pm = _p(mc.loc[k].p_median) if k in mc.index else "--"
            L.append(f"{NAME[k]} & {100*r.d_accuracy:+.2f} & {_p(r.p_accuracy)} & {int(r.wins_accuracy)} & "
                     f"{r.d_roc_auc:+.4f} & {pm} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("significance.tex", "\n".join(L))


def robustness():
    pv = pd.read_csv(os.path.join(RES, "robust_prevalence.csv"))
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Prevalence shift: PR-AUC and precision at 90\% recall when bots are sub-sampled to a realistic share of the test stream (200 draws).}",
         r"\label{tab:prev}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{3.65\% bots} & \multicolumn{2}{c}{10\% bots} \\",
         r"Approach & PR-AUC & P@R90 & PR-AUC & P@R90 \\", r"\midrule"]
    for k in MAIN:
        a = pv[(pv.approach == k) & np.isclose(pv.prevalence, 0.0365)]
        b = pv[(pv.approach == k) & np.isclose(pv.prevalence, 0.10)]
        if len(a):
            L.append(f"{NAME[k]} & {a.pr_auc.iloc[0]:.3f} & {a.prec_at_r90.iloc[0]:.3f} & "
                     f"{b.pr_auc.iloc[0]:.3f} & {b.prec_at_r90.iloc[0]:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out = "\n".join(L)
    f = os.path.join(RES, "robust_lolo.csv")
    if os.path.exists(f):
        lo = pd.read_csv(f)
        piv = lo.pivot(index="language", columns="approach", values="accuracy")
        n = lo.groupby("language").n_test.first()
        cols = [c for c in MAIN if c in piv.columns]
        L = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Leave-one-language-out accuracy (train on all other languages).}",
             r"\label{tab:lolo}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lc" + "c" * len(cols) + r"@{}}", r"\toprule",
             "Lang. & $n$ & " + " & ".join(NAME[c].replace(" (base)", "").replace(" (ours)", "") for c in cols) + r" \\",
             r"\midrule"]
        for l in n.sort_values(ascending=False).index:
            L.append(f"{l} & {n[l]} & " + " & ".join(f"{100*piv.loc[l, c]:.1f}" for c in cols) + r" \\")
        w = lo.assign(w=lo.n_test).groupby("approach").apply(lambda d: np.average(d.accuracy, weights=d.w))
        L.append(r"\midrule")
        L.append("weighted & -- & " + " & ".join(f"{100*w[c]:.1f}" for c in cols) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        out += "\n\n" + "\n".join(L)
    f = os.path.join(RES, "robust_dedup.csv")
    if os.path.exists(f):
        dd = pd.read_csv(f).set_index("approach")
        L = [r"\begin{table}[!t]", r"\centering",
             r"\caption{De-duplicated data (exact duplicate rows removed), 5-fold CV.}",
             r"\label{tab:dedup}", r"\scriptsize", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Approach & Acc. & F1$_w$ & ROC-AUC \\", r"\midrule"]
        for k in MAIN:
            if k in dd.index:
                r = dd.loc[k]
                L.append(f"{NAME[k]} & {r.accuracy:.4f} & {r.f1_weighted:.4f} & {r.roc_auc:.4f} \\\\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        out += "\n\n" + "\n".join(L)
    _w("robustness.tex", out)


def triage():
    t = pd.read_csv(os.path.join(RES, "triage.csv")).groupby("approach").mean(numeric_only=True)
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Uncertainty-aware triage with a 99\% target accuracy on automatic decisions (thresholds chosen on one half, evaluated on the other; mean of 10 evaluations).}",
         r"\label{tab:triage}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Model & Coverage & Review & Auto acc. & FP auto & FP single \\", r"\midrule"]
    for k in ["BASE-XGB-meta", "PROPOSED"]:
        if k in t.index:
            r = t.loc[k]
            L.append(f"{NAME[k]} & {100*r.coverage:.1f}\\% & {100*r.review_rate:.1f}\\% & "
                     f"{100*r.auto_accuracy:.2f}\\% & {r.fp_auto:.1f} & {r.fp_single:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("triage.tex", "\n".join(L))


def efficiency():
    df = pd.read_csv(os.path.join(RES, "cv", "folds.csv"))
    g = df.groupby("approach")[["fit_seconds", "ms_per_1000_pred"]].mean()
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Computational cost (mean over 25 folds, 12-core CPU, no GPU).}",
         r"\label{tab:eff}", r"\scriptsize", r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"Approach & Training (s) & Inference (ms / 1{,}000 acc.) \\", r"\midrule"]
    for k in MAIN:
        if k in g.index:
            L.append(f"{NAME[k]} & {g.loc[k].fit_seconds:.1f} & {g.loc[k].ms_per_1000_pred:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("efficiency.tex", "\n".join(L))


def fourclass():
    """Four-class Mastodon + Cresci-2017 (metadata only): paper protocol (5-fold, seed 42),
    5x5 repeated CV for base vs. CASE-Bot, and the posts-only sensitivity run."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from common.metrics import corrected_resampled_ttest, mcnemar
    p1 = pd.read_csv(os.path.join(RES, "fourclass", "folds.csv")).groupby("approach").mean(numeric_only=True)
    po = pd.read_csv(os.path.join(RES, "fourclass_postsonly", "folds.csv")).groupby("approach").mean(numeric_only=True)
    r5 = pd.read_csv(os.path.join(RES, "fourclass_5x5", "folds.csv"))
    m5 = r5.groupby("approach").mean(numeric_only=True)
    s5 = r5.groupby("approach").std(numeric_only=True)
    L = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Four-class detection on Mastodon + Cresci-2017 with the 18 metadata features "
         r"(the base paper's metadata-only setting, reported accuracy 0.9729). P1: single 5-fold CV, seed 42; "
         r"5$\times$5: repeated CV, seeds 42--46; Posts: accounts with $\geq$1 post only.}",
         r"\label{tab:fourclass}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Approach & Acc. P1 & F1$_w$ P1 & Acc. 5$\times$5 & Log-loss 5$\times$5 & Acc. Posts \\", r"\midrule"]
    for k in ["LR", "RF", "Bot-DenseNet", "MLP", "BASE-XGB-meta", "PROPOSED"]:
        a5 = f"{100*m5.loc[k].accuracy:.2f}$\\pm${100*s5.loc[k].accuracy:.2f}" if k in m5.index else "--"
        ll = f"{m5.loc[k].log_loss:.4f}" if k in m5.index else "--"
        L.append(f"{NAME[k]} & {100*p1.loc[k].accuracy:.2f} & {100*p1.loc[k].f1_weighted:.2f} & {a5} & {ll} & "
                 f"{100*po.loc[k].accuracy:.2f} \\\\")
    # significance, 5x5
    y = np.load(os.path.join(RES, "fourclass_5x5", "y.npy"))
    a = r5[r5.approach == "PROPOSED"].sort_values(["repeat", "fold"])
    b = r5[r5.approach == "BASE-XGB-meta"].sort_values(["repeat", "fold"])
    d = a.accuracy.values - b.accuracy.values
    p = corrected_resampled_ttest(d, int(len(y) * .8), int(len(y) * .2))[1]
    P = np.load(os.path.join(RES, "fourclass_5x5", "oof_PROPOSED.npy"))
    B = np.load(os.path.join(RES, "fourclass_5x5", "oof_BASE-XGB-meta.npy"))
    pm = np.median([mcnemar(y, B[r].argmax(1), P[r].argmax(1))[2] for r in range(P.shape[0])])
    L += [r"\midrule",
          rf"\multicolumn{{6}}{{@{{}}l}}{{CASE-Bot vs.\ base, 5$\times$5: $\Delta$Acc $={100*d.mean():+.2f}$ pp, "
          rf"$p_t={_p(p)}$, wins {int((d > 0).sum())}/25, McNemar median $p={_p(pm)}$}} \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    _w("fourclass.tex", "\n".join(L))


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    for f in (paper_protocol, significance, robustness, triage, efficiency, fourclass):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
