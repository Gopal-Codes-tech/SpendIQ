"""Choose whom to back within a budget, using the model's predictions.

Creator fees are SIMULATED: the dataset has no prices.
Run from the backend folder:  python agents/optimizer.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

DATA = Path(__file__).resolve().parents[1] / "data"
PREDICTIONS = DATA / "processed" / "test_predictions.csv"
if not PREDICTIONS.exists():  # online copy: titles and video IDs removed
    PREDICTIONS = DATA / "demo" / "test_predictions.csv"
RATE_PER_1000 = 1000 # SIMULATED rupees per 1,000 usual views
MIN_FEE = 5000       # SIMULATED smallest fee per post
MAX_SHARE = 0.20     # no single creator may take more than this share
RULE = "middle"    # how to value a post; chosen with agents/tune.py
RULES = {
    "cautious": lambda d: 0.5 * d["pred_low"] + 0.5 * d["pred_mid"],
    "middle": lambda d: d["pred_mid"],
    "high": lambda d: d["pred_high"],
    "expected": lambda d: d["pred_mean"],
}


def load_creators(path=PREDICTIONS, rule=RULE):
    """One upcoming post per creator, with a simulated fee."""
    df = pd.read_csv(path).sort_values("live_at")
    df = df.drop_duplicates("creator_id").reset_index(drop=True)
    # The fee depends only on past performance, never on the real result.
    usual = np.expm1(df["usual_log_views"])
    df["fee"] = np.maximum(MIN_FEE, usual / 1000 * RATE_PER_1000).round(-2)
    df["value"] = RULES[rule](df)
    return df


def plan(creators, budget, max_creators=25, exclude=()):
    """Maximise predicted value without going over budget."""
    pool = creators[(creators["fee"] <= budget * MAX_SHARE)
                    & ~creators["creator_id"].isin(exclude)]
    if pool.empty:
        return pool
    limits = np.vstack([pool["fee"], np.ones(len(pool))])
    result = milp(
        c=-pool["value"].to_numpy(),
        constraints=LinearConstraint(limits, ub=[budget, max_creators]),
        integrality=np.ones(len(pool)), bounds=Bounds(0, 1),
        options={"time_limit": 20},
    )
    if result.x is None:
        raise RuntimeError("Optimiser found no plan: " + result.message)
    return pool[result.x > 0.5].sort_values("value", ascending=False)


def most_followed(creators, budget, max_creators=25):
    """Baseline: buy the biggest creators that still fit."""
    chosen, left = [], budget
    for i, row in creators.sort_values("subscribers", ascending=False).iterrows():
        if len(chosen) < max_creators and row["fee"] <= min(left, budget * MAX_SHARE):
            chosen.append(i)
            left -= row["fee"]
    return creators.loc[chosen]


if __name__ == "__main__":
    creators = load_creators()
    print(f"Creators available: {len(creators)} (fees are SIMULATED)")
    for budget in (1_000_000, 600_000):
        print(f"\nBudget: Rs {budget:,}")
        for name, picks in (("Our plan", plan(creators, budget)),
                            ("Most followed", most_followed(creators, budget))):
            print(f"  {name:<14} creators {len(picks):>2} | spend Rs {picks['fee'].sum():>9,.0f}"
                  f" | predicted {picks['pred_mid'].sum():>11,.0f}"
                  f" | REAL views {picks['views'].sum():>11,.0f}")
            total = max(1, picks["views"].sum())
            print(f"  {'':<14} real views per rupee {total / max(1, picks['fee'].sum()):.1f}"
                  f" | biggest single post {picks['views'].max() / total:.0%} of total")