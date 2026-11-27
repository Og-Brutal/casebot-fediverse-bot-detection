"""Model definitions for the base paper and its baselines, configured as in
Table 2 of Moreno et al. (2026), "Bots into the Fediverse"."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def _prep():
    # Paper Sec 4.2.1: standardise with training statistics, median imputation
    return [SimpleImputer(strategy="median"), StandardScaler()]


def logistic_regression():
    return make_pipeline(*_prep(), LogisticRegression(solver="lbfgs", max_iter=500, random_state=SEED))


def random_forest():
    # Table 2 states max_depth = 2; all other settings scikit-learn defaults.
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(max_depth=2, random_state=SEED, n_jobs=-1))


def xgboost_base(n_classes: int):
    """XGBoost exactly as Table 2 / Sec 4.4 (lr 0.1, depth 6, 100 trees, ss 0.8, cs 0.8, seed 42)."""
    kw = dict(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8,
              colsample_bytree=0.8, random_state=SEED, n_jobs=-1, tree_method="hist")
    if n_classes > 2:
        kw.update(objective="multi:softprob", num_class=n_classes)  # softprob = softmax + probabilities
    else:
        kw.update(objective="binary:logistic")
    return XGBClassifier(**kw)


class _DenseNet(nn.Module):
    def __init__(self, d_in: int, n_out: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.SELU(),
            nn.Linear(hidden, hidden), nn.SELU(),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


class BotDenseNet(BaseEstimator, ClassifierMixin):
    """Bot-DenseNet (Martin-Gutierrez et al., 2021) as configured in Table 2:
    2 x 256 SELU hidden layers, sigmoid/softmax output, (B)CE loss, Adam lr=1e-3,
    batch 256, 10 epochs with early stopping on a 10% validation split."""

    def __init__(self, hidden=256, lr=1e-3, batch_size=256, epochs=10, patience=3, seed=SEED):
        self.hidden, self.lr, self.batch_size = hidden, lr, batch_size
        self.epochs, self.patience, self.seed = epochs, patience, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.imp_ = SimpleImputer(strategy="median").fit(X)
        self.sc_ = StandardScaler().fit(self.imp_.transform(X))
        X = self.sc_.transform(self.imp_.transform(X)).astype(np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        k = len(self.classes_)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.1, stratify=y, random_state=self.seed)
        self.model_ = _DenseNet(X.shape[1], 1 if k == 2 else k, self.hidden)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss() if k == 2 else nn.CrossEntropyLoss()
        Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
        Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)
        best, best_state, wait = np.inf, None, 0
        for _ in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                out = self.model_(Xt[idx])
                loss = loss_fn(out.squeeze(1), yt[idx].float()) if k == 2 else loss_fn(out, yt[idx].long())
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.model_.eval()
            with torch.no_grad():
                out = self.model_(Xv)
                vl = (loss_fn(out.squeeze(1), yv.float()) if k == 2 else loss_fn(out, yv.long())).item()
            if vl < best - 1e-5:
                best, wait = vl, 0
                best_state = {kk: v.clone() for kk, v in self.model_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        X = self.sc_.transform(self.imp_.transform(X)).astype(np.float32)
        self.model_.eval()
        with torch.no_grad():
            out = self.model_(torch.from_numpy(X))
        if len(self.classes_) == 2:
            p = torch.sigmoid(out.squeeze(1)).numpy()
            return np.c_[1 - p, p]
        return torch.softmax(out, 1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
