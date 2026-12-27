"""Required baseline: a language model guesses views from the same information.

Uses a random sample of test videos. All methods are scored on the same rows.
Run from the backend folder:  python agents/llm_baseline.py
"""
import json
import time
import urllib.request

import numpy as np
import pandas as pd

from copilot import CATEGORIES, MODELS, api_key
from optimizer import PREDICTIONS

SAMPLE, BATCH = 100, 20
OUT = PREDICTIONS.with_name("llm_guesses.csv")
PROMPT = ("Guess the number of views each YouTube video will have 3 days after "
          "going live. Use only the information given. Reply with a JSON object "
          'mapping each id to one number, like {"0": 1500}.\n')


def describe(i, r):
    return {
        "id": str(i), "title": str(r["title"]),
        "category": CATEGORIES.get(int(r["category"]) if pd.notna(r["category"]) else 0, "Other"),
        "duration_seconds": r["duration"], "subscribers": r["subscribers"],
        "hour_utc": int(r["hour"]), "weekday": int(r["weekday"]),
        "earlier_videos": int(r["history_count"]),
        "creator_typical_views": round(float(np.expm1(r["usual_log_views"]))),
        "creator_last_video_views": round(float(np.expm1(r["recent_log_views"]))),
        "creator_recent_average_views": round(float(r["recent_avg_views"])),
        "spread_of_log_views": round(float(np.nan_to_num(r["history_spread"])), 2),
    }


def ask(rows):
    body = json.dumps({
        "contents": [{"parts": [{"text": PROMPT + json.dumps(rows, default=str)}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
    }).encode()
    for attempt in range(4):
        for model in MODELS:
            request = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                data=body,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key()})
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    reply = json.load(response)
                guesses = json.loads(reply["candidates"][0]["content"]["parts"][0]["text"])
                return {int(k): float(v) for k, v in guesses.items()}, model
            except Exception as error:  # busy, rate limit or bad reply: retry
                print(f"  {model}: {getattr(error, 'code', type(error).__name__)}")
        time.sleep(20 * (attempt + 1))
    return {}, None


if __name__ == "__main__":
    test = pd.read_csv(PREDICTIONS)
    if "title" not in test or test["title"].fillna("").str.len().max() <= 3:
        raise SystemExit("Run this on your computer, where the full data is.")
    sample = test.sample(min(SAMPLE, len(test)), random_state=42).reset_index(drop=True)
    guesses, used = {}, set()
    for start in range(0, len(sample), BATCH):
        part = sample.iloc[start:start + BATCH]
        answer, model = ask([describe(i, r) for i, r in part.iterrows()])
        guesses.update({i: v for i, v in answer.items() if i in part.index})
        used.add(model)
        print(f"Guessed {len(guesses)} of {len(sample)}")
        time.sleep(5)

    scored = sample.loc[sorted(guesses)].copy()
    if scored.empty:
        raise SystemExit("The language model gave no guesses. Try again later.")
    scored["llm"] = [max(0.0, guesses[i]) for i in scored.index]
    scored.to_csv(OUT, index=False)

    methods = {
        "Our model": scored["pred_mid"],
        "Creator recent median": np.expm1(scored["usual_log_views"]),
        "Creator recent average": scored["recent_avg_views"],
        "Language model guess": scored["llm"],
    }
    print(f"\nRows scored: {len(scored)} | model(s): {', '.join(m for m in used if m)}")
    print("Method                    log error   median error in views")
    for name, guess in methods.items():
        log_error = np.mean(np.abs(np.log1p(scored["views"]) - np.log1p(guess)))
        view_error = np.median(np.abs(scored["views"] - guess))
        print(f"{name:<25} {log_error:>8.3f}   {view_error:>12.0f}")