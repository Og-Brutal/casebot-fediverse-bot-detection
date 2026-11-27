"""Build the four-class Mastodon + Cresci-2017 dataset (base paper, Sec. 3 / 5.5).

Classes (as in the base paper):
  0 human          Mastodon non-bots (2,243) + Cresci genuine_accounts
  1 mastodon_bot   Mastodon self-identified bots (2,862)
  2 social_bot     Cresci social_spambots_1 + _2 + _3 (paper: 4,912)
  3 spam_bot       Cresci traditional_spambots_1 (paper: 1,000)

The 18 metadata features of the Zenodo release are recomputed for every Cresci
account from users.csv and the account's 20 most recent tweets (tweets.csv).
Embeddings are not built: the Mastodon release ships pre-computed vectors
whose exact encoder/pooling are unknown, so mixing in self-computed Cresci
vectors would create an artificial platform signal. We therefore evaluate the
paper's metadata-only setting (its Table 7 reports acc 0.9729 for it).

Usage (from code/):  python -m cresci.build
"""
from __future__ import annotations

import difflib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data import load, META  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "cresci2017", "raw", "datasets_full.csv")
OUT = os.path.join(ROOT, "data", "cache", "fourclass.parquet")
N_POSTS = 20

GROUPS = {"genuine_accounts": 0, "social_spambots_1": 2, "social_spambots_2": 2,
          "social_spambots_3": 2, "traditional_spambots_1": 3}
TWEET_COLS = ["user_id", "timestamp", "reply_count", "retweet_count", "favorite_count",
              "num_hashtags", "num_urls", "num_mentions", "possibly_sensitive"]


def _username_feats(u: str, name: str) -> dict:
    u = u if isinstance(u, str) else ""
    name = name if isinstance(name, str) else ""
    return dict(
        username_length=len(u),
        username_num_digits=sum(c.isdigit() for c in u),
        username_num_letters=sum(c.isalpha() for c in u),
        username_num_special=sum(not c.isalnum() for c in u),
        username_starts_with_digit=int(u[:1].isdigit()),
        username_ends_with_digit=int(u[-1:].isdigit()),
        fuzzy_score=round(100 * difflib.SequenceMatcher(None, u.lower(), name.lower()).ratio()),
    )


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _post_feats(folder: str) -> pd.DataFrame:
    path = os.path.join(RAW, folder + ".csv", "tweets.csv")
    parts = []
    for ch in pd.read_csv(path, usecols=TWEET_COLS, chunksize=500_000, dtype=str,
                          on_bad_lines="skip", encoding_errors="ignore", engine="c"):
        ch = ch.assign(ts=pd.to_datetime(ch.timestamp, errors="coerce"))
        for c in TWEET_COLS[2:]:
            ch[c] = _num(ch[c]).fillna(0)
        ch["user_id"] = _num(ch.user_id)
        parts.append(ch.drop(columns="timestamp").dropna(subset=["user_id"]))
    tw = pd.concat(parts, ignore_index=True)
    tw = tw.sort_values(["user_id", "ts"], ascending=[True, False])
    tw = tw.groupby("user_id").head(N_POSTS)
    g = tw.groupby("user_id")
    return pd.DataFrame({
        "avg_reply_count": g.reply_count.mean(), "avg_retweet_count": g.retweet_count.mean(),
        "avg_favorite_count": g.favorite_count.mean(), "avg_num_tags": g.num_hashtags.mean(),
        "avg_num_urls": g.num_urls.mean(), "avg_num_mentions": g.num_mentions.mean(),
        "avg_possibly_sensitive": g.possibly_sensitive.mean().clip(0, 1),
    })


def _user_feats(folder: str) -> pd.DataFrame:
    u = pd.read_csv(os.path.join(RAW, folder + ".csv", "users.csv"), dtype=str, encoding_errors="ignore")
    created = pd.to_datetime(u.timestamp, errors="coerce")
    alt = pd.to_datetime(_num(u.created_at.str.rstrip("L")), unit="ms", errors="coerce")
    created = created.fillna(alt)
    crawled = pd.to_datetime(u.crawled_at, errors="coerce")
    crawled = crawled.where(crawled.dt.year > 2000, pd.to_datetime(u.updated, errors="coerce"))
    rows = [_username_feats(s, n) for s, n in zip(u.screen_name, u.name)]
    f = pd.DataFrame(rows)
    f["followers_count"] = _num(u.followers_count).values
    f["following_count"] = _num(u.friends_count).values
    f["statuses_count"] = _num(u.statuses_count).values
    f["days"] = ((crawled - created).dt.total_seconds() / 86400).values
    f["language"] = u.lang.values
    f["user_id"] = _num(u.id).values
    return f


def build() -> pd.DataFrame:
    frames = []
    for folder, cls in GROUPS.items():
        uf = _user_feats(folder)
        pf = _post_feats(folder)
        # The released genuine tweets.csv covers only 1,083 of 3,474 users, yet the
        # paper reports ~3,394 genuine accounts, so users without posts are kept and
        # their post averages set to 0 (mean over zero posts). `has_posts` allows the
        # sensitivity analysis that drops them.
        df = uf.merge(pf, left_on="user_id", right_index=True, how="left")
        df["has_posts"] = df["avg_num_urls"].notna().astype(int)
        df[list(pf.columns)] = df[list(pf.columns)].fillna(0.0)
        df = df.dropna(subset=["days", "followers_count", "statuses_count"])
        df["cls"], df["source"] = cls, folder
        print(f"{folder:24s} users={len(uf):5d} kept={len(df):5d} with_posts={df.has_posts.sum():5d}", flush=True)
        frames.append(df)
    cre = pd.concat(frames, ignore_index=True)
    meta, _, _ = load()
    mas = meta[META + ["language"]].copy()
    mas["cls"] = np.where(meta.bot.values == 1, 1, 0)
    mas["source"] = "mastodon"
    mas["user_id"] = np.nan
    mas["has_posts"] = 1
    full = pd.concat([mas, cre[mas.columns]], ignore_index=True)
    full[META] = full[META].astype(float)
    full.to_parquet(OUT)
    print(full.groupby(["cls", "source"]).size().to_string())
    print("missing per feature:\n", full[META].isna().sum()[lambda s: s > 0].to_string())
    return full


if __name__ == "__main__":
    build()
