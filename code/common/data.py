"""Data loading for the Bot Into The Fediverse dataset (Zenodo 10.5281/zenodo.17987595).

The CSV stores two 768-d multilingual-BERT embeddings per row as numpy-style
string arrays ("[ 1.6e-01 -3.1e-01 ...]") spanning several physical lines.
We parse them once and cache everything as compact .npy / .parquet files.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_CSV = os.path.join(ROOT, "data", "botsintothefediverse.csv")
CACHE = os.path.join(ROOT, "data", "cache")

# Feature families exactly as defined in the base paper (Sec. 4.2 / 5.4)
USERNAME_FEATS = [
    "username_length", "username_num_digits", "username_num_letters",
    "username_num_special", "username_starts_with_digit",
    "username_ends_with_digit", "fuzzy_score",
]
ACCOUNT_FEATS = ["followers_count", "following_count", "statuses_count", "days"]
USER_META = USERNAME_FEATS + ACCOUNT_FEATS
POST_META = [
    "avg_reply_count", "avg_retweet_count", "avg_favorite_count",
    "avg_num_tags", "avg_num_urls", "avg_num_mentions", "avg_possibly_sensitive",
]
META = USER_META + POST_META
LABEL = "bot"


def _parse_emb(s) -> np.ndarray:
    if not isinstance(s, str) or len(s) < 3:
        return np.full(768, np.nan, dtype=np.float32)
    v = np.array(s.strip()[1:-1].split(), dtype=np.float32)
    if v.size != 768:
        return np.full(768, np.nan, dtype=np.float32)
    return v


def build_cache(chunksize: int = 2000) -> None:
    os.makedirs(CACHE, exist_ok=True)
    metas, notes, posts = [], [], []
    for chunk in pd.read_csv(RAW_CSV, chunksize=chunksize):
        notes.append(np.stack([_parse_emb(s) for s in chunk["note_emb"]]))
        posts.append(np.stack([_parse_emb(s) for s in chunk["twets_emb"]]))
        metas.append(chunk.drop(columns=["note_emb", "twets_emb"]))
    meta = pd.concat(metas, ignore_index=True)
    meta.to_parquet(os.path.join(CACHE, "meta.parquet"))
    np.save(os.path.join(CACHE, "note_emb.npy"), np.concatenate(notes))
    np.save(os.path.join(CACHE, "post_emb.npy"), np.concatenate(posts))


def load(mmap: bool = True):
    """Return (meta DataFrame, note_emb array, post_emb array)."""
    if not os.path.exists(os.path.join(CACHE, "meta.parquet")):
        build_cache()
    mode = "r" if mmap else None
    meta = pd.read_parquet(os.path.join(CACHE, "meta.parquet"))
    note = np.load(os.path.join(CACHE, "note_emb.npy"), mmap_mode=mode)
    post = np.load(os.path.join(CACHE, "post_emb.npy"), mmap_mode=mode)
    return meta, note, post


if __name__ == "__main__":
    build_cache()
    m, n, p = load()
    print(m.shape, n.shape, p.shape)
    print(m[LABEL].value_counts())
