"""Proposed method: CASE-Bot
(Calibrated, Augmented, Stacked Ensemble for Fediverse bot detection).

Pipeline (everything inside .fit() sees ONLY training data):
  1. Feature augmentation
       a. behavioural ratios / log transforms (features.behavioural)
       b. label-free embedding descriptors (features.embedding_descriptors)
       c. language indicators
       d. out-of-fold SUPERVISED PROBES: logistic probes on the note and post
          embeddings and a kNN probe on log-metadata; for training rows the
          probe outputs are produced by an inner K-fold so no row ever sees
          its own label (prevents stacking leakage).
       e. PCA projections of each embedding (fit on training rows).
  2. Level-0 learners: LightGBM, CatBoost, XGBoost, ExtraTrees (heterogeneous
     inductive biases -> decorrelated errors).
  3. Level-1 meta-learner: L2 logistic regression on inner-OOF level-0 probabilities
     (stacked generalisation, Wolpert 1992).
  4. Probability calibration of the stacked output (the meta-learner is itself
     a Platt-type calibrator fitted on out-of-fold scores).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost as cb
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common.data import META
from proposed.features import behavioural, embedding_descriptors, language_codes

N_JOBS = int(os.environ.get("CASEBOT_THREADS", os.cpu_count() or 4))  # threads per learner


def default_learners(seed: int = 0, n_classes: int = 2):
    multi = n_classes > 2
    return {
        "lgbm": lgb.LGBMClassifier(n_estimators=1100, learning_rate=0.025, num_leaves=53,
                                   min_child_samples=16, subsample=0.73, subsample_freq=1,
                                   colsample_bytree=0.5, reg_lambda=0.05, verbose=-1,
                                   random_state=seed, n_jobs=N_JOBS),
        "catboost": cb.CatBoostClassifier(iterations=1500, learning_rate=0.03, depth=6,
                                          verbose=0, random_seed=seed, thread_count=N_JOBS, allow_writing_files=False,
                                          loss_function="MultiClass" if multi else "Logloss"),
        "xgb": XGBClassifier(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8,
                             colsample_bytree=0.5, min_child_weight=2, tree_method="hist",
                             random_state=seed, n_jobs=N_JOBS),
        "extratrees": ExtraTreesClassifier(n_estimators=600, min_samples_leaf=1,
                                           max_features=0.4, random_state=seed, n_jobs=N_JOBS),
    }


def _probe_lin():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def _probe_knn():
    return make_pipeline(StandardScaler(), KNeighborsClassifier(15, weights="distance"))


class CaseBot(BaseEstimator, ClassifierMixin):
    def __init__(self, use_behavioural=True, use_descriptors=True, use_language=True,
                 use_probes=True, use_pca=True, n_pca=16, learners=None,
                 stack=True, inner_folds=5, seed=0):
        self.use_behavioural, self.use_descriptors = use_behavioural, use_descriptors
        self.use_language, self.use_probes, self.use_pca = use_language, use_probes, use_pca
        self.n_pca, self.learners, self.stack = n_pca, learners, stack
        self.inner_folds, self.seed = inner_folds, seed

    # ------------------------------------------------------------------ features
    def _static(self, meta, note, post):
        blocks = [meta[META].astype(np.float32).reset_index(drop=True)]
        if self.use_behavioural:
            blocks.append(behavioural(meta).reset_index(drop=True))
        if self.use_descriptors:
            blocks.append(embedding_descriptors(note, post))
        if self.use_language:
            L, self.lang_top_ = language_codes(meta, getattr(self, "lang_top_", None))
            blocks.append(L.reset_index(drop=True))
        return pd.concat(blocks, axis=1)

    def _probe_inputs(self, meta, note, post):
        return {"note": np.asarray(note, np.float32), "post": np.asarray(post, np.float32),
                "meta": np.log1p(meta[META].values.astype(np.float32))}

    def _fit_probes(self, P, y):
        """Return inner-OOF probe outputs for training rows and store fitted probes."""
        k = len(self.classes_)
        cols = []
        self.probes_ = {}
        skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed + 101)
        for name, X in P.items():
            mk = _probe_knn if name == "meta" else _probe_lin
            oof = np.zeros((len(y), k))
            for tr, va in skf.split(X, y):
                oof[va] = mk().fit(X[tr], y[tr]).predict_proba(X[va])
            self.probes_[name] = mk().fit(X, y)
            cols.append(oof[:, 1:])  # drop one redundant column
        return np.hstack(cols)

    def _apply_probes(self, P):
        return np.hstack([self.probes_[n].predict_proba(X)[:, 1:] for n, X in P.items()])

    def _features(self, meta, note, post, y=None):
        Sdf = self._static(meta, note, post)
        S = Sdf.values
        self.n_static_ = S.shape[1]
        names = list(Sdf.columns)
        blocks = [S]
        if self.use_probes:
            P = self._probe_inputs(meta, note, post)
            blocks.append(self._fit_probes(P, y) if y is not None else self._apply_probes(P))
            names += ["probe_note", "probe_post", "probe_knn_meta"]
        if self.use_pca:
            if y is not None:
                self.pca_ = {n: PCA(self.n_pca, random_state=self.seed).fit(E)
                             for n, E in (("note", note), ("post", post))}
            blocks += [self.pca_["note"].transform(note), self.pca_["post"].transform(post)]
            names += [f"pca_note_{i}" for i in range(self.n_pca)] + [f"pca_post_{i}" for i in range(self.n_pca)]
        self.feature_names_ = names
        return np.hstack(blocks).astype(np.float32)

    # ---------------------------------------------------------------- estimator
    def fit(self, data, y):
        meta, note, post = data
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        X = self._features(meta, note, post, y)
        base = self.learners or default_learners(self.seed, k)
        self.level0_ = {}
        if self.stack and len(base) > 1:
            skf = StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed + 202)
            Z = np.zeros((len(y), len(base) * (k - 1 if k == 2 else k)))
            for tr, va in skf.split(X, y):
                for j, (n, est) in enumerate(base.items()):
                    pr = clone(est).fit(self._cols(n, X[tr]), y[tr]).predict_proba(self._cols(n, X[va]))
                    w = pr[:, 1:] if k == 2 else pr
                    Z[va, j * w.shape[1]:(j + 1) * w.shape[1]] = w
            self.meta_ = LogisticRegression(C=1.0, max_iter=2000).fit(self._logit(Z), y)
        for n, est in base.items():
            self.level0_[n] = clone(est).fit(self._cols(n, X), y)
        return self

    def _cols(self, name, X):
        """Learners whose name ends in '@static' see only the probe-free static view."""
        return X[:, :self.n_static_] if name.endswith("@static") else X

    @staticmethod
    def _logit(Z):
        Z = np.clip(Z, 1e-6, 1 - 1e-6)
        return np.log(Z / (1 - Z))

    def level0_proba(self, data):
        meta, note, post = data
        X = self._features(meta, note, post)
        return {n: est.predict_proba(self._cols(n, X)) for n, est in self.level0_.items()}

    def predict_proba(self, data):
        P = self.level0_proba(data)
        k = len(self.classes_)
        if self.stack and len(P) > 1:
            Z = np.hstack([p[:, 1:] if k == 2 else p for p in P.values()])
            return self.meta_.predict_proba(self._logit(Z))
        return np.mean(list(P.values()), axis=0)

    def predict(self, data):
        return self.classes_[self.predict_proba(data).argmax(1)]
