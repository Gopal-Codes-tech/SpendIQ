"""Pick the optimiser's valuation rule on OLDER data (never the test set).

Run from the backend folder:  python agents/tune.py
"""
import numpy as np

from optimizer import PREDICTIONS, RULES, load_creators, most_followed, plan

CALIB = PREDICTIONS.with_name("calib_predictions.csv")
results = {}
for rule in RULES:
    creators = load_creators(CALIB, rule)
    rng = np.random.default_rng(42)
    ratios = []
    for _ in range(20):
        pool = creators.sample(frac=0.7, random_state=int(rng.integers(1e9)))
        for budget in (1_000_000, 600_000):
            for limit in (10, 25, 60):
                ours = plan(pool, budget, limit)
                theirs = most_followed(pool, budget, limit)
                rate = [p["views"].sum() / max(1, p["fee"].sum()) for p in (ours, theirs)]
                ratios.append(rate[0] / max(rate[1], 1e-9))
    ratios = np.array(ratios)
    results[rule] = (np.median(ratios), (ratios > 1).mean() * 100)

print(f"Calibration creators: {len(creators)}")
print("rule        views/Rs compared with most followed   wins")
for rule, (ratio, wins) in results.items():
    print(f"{rule:<11} {ratio:>10.2f}x {wins:>33.0f}%")
best = max(results, key=lambda r: results[r])
print(f'\nBest rule: {best}. Set RULE = "{best}" in agents/optimizer.py')