"""Trend Scout, Campaign Auditor and the rule that settles their disagreements.

Uses only results already known on the planning date ("today").
Run from the backend folder:  python agents/signals.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from optimizer import PREDICTIONS, load_creators, plan

POSTS = PREDICTIONS.with_name("posts.csv")
HORIZON = 3
CATEGORIES = {1: "Film", 2: "Autos", 10: "Music", 15: "Pets", 17: "Sports",
              19: "Travel", 20: "Gaming", 22: "People & Blogs", 23: "Comedy",
              24: "Entertainment", 25: "News", 26: "Howto & Style",
              27: "Education", 28: "Science & Tech", 29: "Nonprofits"}
# Words that make a title worth a human look before a brand appears next to it.
SENSITIVE = r"\b(?:kill|killed|murder|death|dead|war|attack|sex|nude|drunk|gambling|betting|scam)\b"


def known_posts(today):
    posts = pd.read_csv(POSTS)
    posts["live_at"] = pd.to_datetime(posts["live_at"], utc=True, format="ISO8601")
    return posts[posts["live_at"] + pd.Timedelta(days=HORIZON) <= today]


def trend_scout(history):
    """Forecast each category's performance from its daily trend line."""
    daily = history.groupby(["category", history["live_at"].dt.date])["target"].agg(["median", "size"])
    daily = daily[daily["size"] >= 5]
    out = {}
    for category, days in daily.groupby(level=0):
        days = days.tail(14)
        if len(days) < 4:
            continue  # too little history to call a trend
        x = np.array([(d - days.index[0][1]).days for _, d in days.index])
        slope = np.polyfit(x, days["median"], 1, w=np.sqrt(days["size"]))[0]
        out[category] = float(np.clip(slope, -0.05, 0.05))
    return out


def campaign_auditor(history, creators):
    """Flag unusual number patterns (to check, not an accusation) and titles."""
    def table(df):
        gap = np.log1p(df["subscribers"].fillna(0)) - df["usual_log_views"]
        change = df["recent_log_views"] - df["usual_log_views"]
        return np.column_stack([gap, change, df["history_spread"].fillna(0)])

    past = history.drop_duplicates("creator_id", keep="last")
    model = IsolationForest(contamination=0.05, random_state=42).fit(table(past))
    unusual = model.predict(table(creators)) == -1
    sensitive = creators["title"].fillna("").str.lower().str.contains(SENSITIVE, regex=True)
    return unusual, sensitive.to_numpy()


def settle(creators, today):
    """Auditor outranks Trend Scout: a flagged creator never gets a trend boost."""
    history = known_posts(today)
    trends = trend_scout(history)
    unusual, sensitive = campaign_auditor(history, creators)
    out = creators.copy()
    slope = out["category"].map(trends).fillna(0.0)
    factor, notes = [], []
    for s, odd, risky in zip(slope, unusual, sensitive):
        rising = s > 0.01
        if risky:
            factor.append(0.0)
            notes.append("Left out: title needs a brand-safety check")
        elif odd:
            factor.append(0.5)
            notes.append("Topic is rising, but numbers look unusual: value halved, check first"
                         if rising else "Numbers look unusual: value halved, check first")
        else:
            factor.append(1 + 2 * s)
            notes.append("Topic rising" if rising else
                         "Topic cooling" if s < -0.01 else "Topic steady")
    out["value"] = out["value"] * factor
    out["note"] = notes
    out["topic"] = out["category"].map(CATEGORIES).fillna("Other")
    return out, trends


if __name__ == "__main__":
    creators = load_creators()
    today = pd.to_datetime(creators["live_at"], utc=True, format="ISO8601").min()
    checked, trends = settle(creators, today)
    print("Planning date:", today.date())
    print("Trend slopes (per day):",
          {CATEGORIES.get(int(k), k): round(v, 3) for k, v in trends.items()} or "not enough history")
    print("\nAuditor and Trend Scout notes:")
    print(checked["note"].value_counts().to_string())
    before, after = plan(creators, 1_000_000), plan(checked[checked["value"] > 0], 1_000_000)
    changed = set(before["creator_id"]) ^ set(after["creator_id"])
    print(f"\nCreators swapped in or out by the agents: {len(changed)}")
    print(after[["creator_id", "topic", "fee", "pred_low", "pred_high", "note"]]
          .head(8).round(0).to_string(index=False))