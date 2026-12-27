"""Repeat the plan test on many random creator pools.

One viral post can decide a single comparison, so each run keeps a random
70% of creators and compares both strategies on their REAL views.
Run from the backend folder:  python agents/evaluate.py
"""
import numpy as np

from optimizer import load_creators, most_followed, plan

RUNS = 50
creators = load_creators()

print(f"{RUNS} runs per row. Fees are SIMULATED.")
print("budget     max  | our views/Rs  theirs | our wins: total  per-Rs  without top post")
for budget in (1_000_000, 600_000):
    for limit in (10, 25, 60):
        rng = np.random.default_rng(42)
        rates, wins = [], []
        for _ in range(RUNS):
            pool = creators.sample(frac=0.7, random_state=int(rng.integers(1e9)))
            results = []
            for picks in (plan(pool, budget, limit), most_followed(pool, budget, limit)):
                total = picks["views"].sum()
                results.append((total, total / max(1, picks["fee"].sum()),
                                total - picks["views"].max()))
            ours, theirs = results
            rates.append((ours[1], theirs[1]))
            wins.append([a > b for a, b in zip(ours, theirs)])
        rate = np.median(rates, axis=0)
        share = np.mean(wins, axis=0) * 100
        print(f"{budget:>9,}  {limit:>3}  | {rate[0]:>11.1f}  {rate[1]:>6.1f} |"
              f" {share[0]:>14.0f}%  {share[1]:>5.0f}%  {share[2]:>15.0f}%")