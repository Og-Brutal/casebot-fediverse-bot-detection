"""Merge per-fold part files (from `run_fourclass --fold k`, e.g. run on Kaggle)
into the standard folds.csv / oof_<name>.npy of a four-class results folder.

Usage (from code/):
  python -m cresci.merge_folds PROPOSED                  # results/fourclass
  python -m cresci.merge_folds PROPOSED --posts-only     # results/fourclass_postsonly
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--posts-only", action="store_true")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", "fourclass_postsonly" if a.posts_only else "fourclass")
    tag = f"{'postsonly_' if a.posts_only else ''}{a.name}"
    parts = sorted(glob.glob(os.path.join(out, f"part_{tag}_f[0-4].npz")))
    folds = [int(p[-5]) for p in parts]
    if sorted(folds) != [0, 1, 2, 3, 4]:
        raise SystemExit(f"need folds 0-4 in {out}, found {folds}")
    df = pd.read_parquet(os.path.join(ROOT, "data", "cache", "fourclass.parquet"))
    n = int((df.has_posts == 1).sum()) if a.posts_only else len(df)
    oof = np.zeros((1, n, 4))
    seen = np.zeros(n, bool)
    rows = []
    for p in parts:
        z = np.load(p)
        oof[0, z["te"]] = z["proba"]
        seen[z["te"]] = True
        rows.append(pd.read_csv(p[:-4] + ".csv"))
    if not seen.all():
        raise SystemExit("the fold files do not cover every account")
    np.save(os.path.join(out, f"oof_{a.name}.npy"), oof)
    new = pd.concat(rows, ignore_index=True)
    path = os.path.join(out, "folds.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[old.approach != a.name], new], ignore_index=True)
    new.to_csv(path, index=False)
    print(new.groupby("approach")[["accuracy", "f1_weighted", "log_loss"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
