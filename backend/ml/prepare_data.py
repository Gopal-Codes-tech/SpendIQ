"""Turn the public view-time-series dataset into a model-ready table.

Source: Sloth, G., "YouTube Videos With View Count Time Series",
Zenodo, doi:10.5281/zenodo.14602718, CC BY 4.0.

Assumption: the dataset has no publish date, so the first recorded reading
is treated as the time the video went live. Subscriber counts have no
timestamp and may have been recorded later.

Run from the backend folder:  python ml/prepare_data.py
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://zenodo.org/records/14602718/files/videos.pkl?download=1"
MD5 = "c87a70e4ff0c437d58513f5e60830225"
DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw" / "videos.pkl"
OUT = DATA / "processed" / "posts.csv"
HORIZON = 3      # we predict views 3 days after going live
MIN_HISTORY = 3  # earlier videos needed to know a creator's "usual"


def download():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading dataset (about 62 MB)...")
        urllib.request.urlretrieve(URL, RAW)
    # A pickle file can run code, so load it only if it is the expected file.
    if hashlib.md5(RAW.read_bytes()).hexdigest() != MD5:
        raise SystemExit(f"Checksum mismatch. Delete {RAW} and run again.")


def views_at_horizon(series):
    """Interpolated views at HORIZON days, or NaN if not tracked that long."""
    if len(series) < 2:
        return np.nan, np.nan
    points = sorted(series, key=lambda p: p[1])
    start = points[0][1]
    days = [(t - start).total_seconds() / 86400 for _, t in points]
    if days[-1] < HORIZON:
        return np.nan, pd.Timestamp(start)
    return float(np.interp(HORIZON, days, [float(v) for v, _ in points])), pd.Timestamp(start)


def build(raw):
    df = raw.drop_duplicates("video_id")
    df = df[df["blacklisted"].astype(str) != "True"].copy()
    result = [views_at_horizon(s) for s in df["view_timeseries"]]
    df["views"] = [r[0] for r in result]
    df["live_at"] = pd.to_datetime([r[1] for r in result], utc=True)
    df = df.dropna(subset=["views", "live_at", "channel_title"])
    for col in ["subscribers", "duration", "category"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Hide creator names: replace each channel with a neutral ID.
    df = df.sort_values(["live_at", "video_id"]).reset_index(drop=True)
    codes = pd.factorize(df["channel_title"])[0]
    df["creator_id"] = [f"creator_{c:05d}" for c in codes]

    rows = []
    for _, group in df.groupby("creator_id", sort=False):
        done_at = group["live_at"] + pd.Timedelta(days=HORIZON)
        for i, row in group.iterrows():
            # Only videos whose 3-day result was already known before this one.
            past = group.loc[done_at <= row["live_at"], "views"]
            if len(past) < MIN_HISTORY:
                continue
            logs = np.log1p(past.tail(10))
            usual = float(logs.median())
            rows.append({
                "video_id": row["video_id"], "creator_id": row["creator_id"],
                "live_at": row["live_at"], "title": row["title"],
                "category": row["category"], "duration": row["duration"],
                "subscribers": row["subscribers"],
                "hour": row["live_at"].hour, "weekday": row["live_at"].day_of_week,
                "history_count": len(past), "usual_log_views": usual,
                "recent_log_views": float(logs.iloc[-1]),
                "history_spread": float(logs.std()),
                "recent_avg_views": float(past.tail(10).mean()),
                "views": round(row["views"]),
                "target": float(np.log1p(row["views"]) - usual),
            })
    return pd.DataFrame(rows).sort_values("live_at")


if __name__ == "__main__":
    download()
    posts = build(pd.read_pickle(RAW))
    if posts.empty:
        raise SystemExit("No usable rows. Send this message back.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    posts.to_csv(OUT, index=False)
    print("Saved:", OUT)
    print("Rows:", len(posts), "| Creators:", posts["creator_id"].nunique())
    print("Dates:", posts["live_at"].min(), "to", posts["live_at"].max())
    print(posts[["views", "history_count", "target"]].describe().round(2))