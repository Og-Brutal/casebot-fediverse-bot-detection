"""Feature engineering for the proposed method.

Three groups, each motivated by a gap identified in the literature review:
  (1) behavioural ratios / log transforms of metadata (scale-free activity signals),
  (2) label-free embedding descriptors (norms, note-post cosine, duplicate/template bios),
  (3) supervised embedding probes computed strictly out-of-fold (see stacking.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1.0


def behavioural(meta: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=meta.index)
    fol, fng = meta["followers_count"], meta["following_count"]
    st, days = meta["statuses_count"], meta["days"].clip(lower=1)
    for c in ["followers_count", "following_count", "statuses_count", "days"]:
        f[f"log_{c}"] = np.log1p(meta[c])
    f["follow_ratio"] = np.log1p(fol) - np.log1p(fng)
    f["reciprocity"] = fng / (fol + fng + EPS)
    f["follows_nobody"] = (fng == 0).astype(np.float32)
    f["posts_per_day"] = np.log1p(st / days)
    f["followers_per_day"] = np.log1p(fol / days)
    f["followers_per_post"] = np.log1p(fol / (st + EPS))
    eng = meta["avg_reply_count"] + meta["avg_retweet_count"] + meta["avg_favorite_count"]
    f["engagement"] = np.log1p(eng)
    f["engagement_per_follower"] = np.log1p(eng / (fol + EPS) * 1000)
    f["url_tag_ratio"] = meta["avg_num_urls"] / (meta["avg_num_tags"] + meta["avg_num_urls"] + 0.1)
    f["broadcast_index"] = (meta["avg_num_urls"] + meta["avg_num_tags"]) / (meta["avg_num_mentions"] + meta["avg_reply_count"] + 0.1)
    f["conversational"] = meta["avg_num_mentions"] + meta["avg_reply_count"]
    f["digit_frac"] = meta["username_num_digits"] / meta["username_length"].clip(lower=1)
    f["special_frac"] = meta["username_num_special"] / meta["username_length"].clip(lower=1)
    return f.astype(np.float32)


def embedding_descriptors(note: np.ndarray, post: np.ndarray) -> pd.DataFrame:
    """Label-free descriptors. Duplicate counts are computed over the whole
    corpus without labels (transductive but leakage-free)."""
    note = np.asarray(note, dtype=np.float32)
    post = np.asarray(post, dtype=np.float32)
    nn_ = np.linalg.norm(note, axis=1)
    pn = np.linalg.norm(post, axis=1)
    cos = (note * post).sum(1) / (nn_ * pn + 1e-8)
    f = pd.DataFrame({"note_norm": nn_, "post_norm": pn, "note_post_cos": cos})
    for name, E in [("note", note), ("post", post)]:
        key = pd.Series([hash(r.tobytes()) for r in np.round(E, 3)])
        f[f"{name}_dup_count"] = np.log1p(key.map(key.value_counts()).values - 1)
    return f.astype(np.float32)


def language_codes(meta: pd.DataFrame, top: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    lang = meta["language"].fillna("unk").astype(str)
    if top is None:
        top = lang.value_counts().index[:12].tolist()
    f = pd.DataFrame({f"lang_{l}": (lang == l).astype(np.float32) for l in top}, index=meta.index)
    f["lang_other"] = (~lang.isin(top)).astype(np.float32)
    return f, top
