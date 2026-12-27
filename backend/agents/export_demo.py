"""Make a small copy of the data that is safe to publish.

Removes video titles and video IDs. The only title information kept is
whether the brand-safety check flagged it.
Run from the backend folder:  python agents/export_demo.py
"""
from pathlib import Path

import pandas as pd

from signals import SENSITIVE

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "demo"
OUT.mkdir(parents=True, exist_ok=True)

for name in ("posts.csv", "test_predictions.csv"):
    df = pd.read_csv(DATA / "processed" / name)
    flagged = df["title"].fillna("").str.lower().str.contains(SENSITIVE, regex=True)
    # "war" is a stand-in word so the brand-safety check gives the same answer.
    df["title"] = flagged.map({True: "war", False: ""})
    df.drop(columns=["video_id"]).to_csv(OUT / name, index=False)
    print("Saved", OUT / name, "| rows:", len(df), "| flagged:", int(flagged.sum()))