"""Plain-language campaign co-pilot.

The language model only turns the manager's words into a small instruction.
Every number in a reply is computed here from the models and data.

Put GEMINI_API_KEY=your-key in backend/.env, then from the backend folder:
    python agents/copilot.py
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

import pandas as pd

from optimizer import MAX_SHARE, PREDICTIONS, load_creators, plan
from signals import CATEGORIES, settle

MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]  # second is the backup
ENV = PREDICTIONS.parents[2] / ".env"
MAX_CREATORS = 25

PROMPT = """You read a brand manager's message about a creator campaign.
Reply with JSON only, with these keys:
"action": "new_plan", "set_budget", "why_not", "exclude", "approve" or "other"
"budget": rupees as a number, or null (10 lakh = 1000000)
"categories": for new_plan, the best 2 to 5 from this list: %s
"creator_id": like "creator_00012", or null
"question": one short question only if you cannot act without the answer, else null
"summary": one sentence saying what you understood, with NO numbers
Current state: %s
Message: %s"""


def api_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit(f"No API key. Add GEMINI_API_KEY=... to {ENV}")


def ask_llm(message, state):
    text = PROMPT % (", ".join(CATEGORIES.values()), json.dumps(state), message)
    body = json.dumps({"contents": [{"parts": [{"text": text}]}],
                       "generationConfig": {"responseMimeType": "application/json"}})
    for model in MODELS:
        request = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            data=body.encode(),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key()})
        for attempt in range(2):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    reply = json.load(response)
                return json.loads(reply["candidates"][0]["content"]["parts"][0]["text"])
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as error:
                print(f"  ({model} unavailable: {getattr(error, 'code', type(error).__name__)})")
                time.sleep(2)
    print("  (Using the offline keyword reader instead of the language model.)")
    return offline_reader(message)


def offline_reader(message):
    """Very simple backup so the demo still works when the model is down."""
    text = message.lower().replace(",", "")
    money = re.search(r"(\d+(?:\.\d+)?)\s*(lakh|lac)", text)
    plain = re.search(r"(?<![_\d])\d{5,9}(?!\d)", text)
    budget = float(money[1]) * 100_000 if money else float(plain[0]) if plain else None
    creator = re.search(r"creator_\d+", text)
    action = "other"
    if creator and re.search(r"\bwhy\b", text):
        action = "why_not"
    elif creator and re.search(r"remove|exclude|drop|without", text):
        action = "exclude"
    elif text.strip().startswith("approve"):
        action = "approve"
    elif re.search(r"launch|campaign|promot|brand|awareness", text):
        action = "new_plan"
    elif budget:
        action = "set_budget"
    topics = {"Howto & Style": "sunscreen|skin|beauty|makeup|fashion",
              "People & Blogs": "sunscreen|college|student|lifestyle",
              "Entertainment": "college|student|youth",
              "Science & Tech": "tech|phone|laptop|app", "Gaming": "gam(e|ing)",
              "Sports": "sport|fitness|shoe", "Education": "education|course|exam"}
    return {"action": action, "budget": budget,
            "creator_id": creator[0] if creator else None,
            "categories": [t for t, words in topics.items() if re.search(words, text)],
            "summary": "(offline reader) Here is what I understood."}


class Session:
    def __init__(self):
        creators = load_creators()
        today = pd.to_datetime(creators["live_at"], utc=True, format="ISO8601").min()
        self.creators, _ = settle(creators, today)
        self.budget, self.categories, self.excluded = 1_000_000, [], set()

    def pool(self):
        pool = self.creators[self.creators["value"] > 0]
        if self.categories:
            pool = pool[pool["topic"].isin(self.categories)]
        return pool[~pool["creator_id"].isin(self.excluded)]

    def picks(self):
        return plan(self.pool(), self.budget, MAX_CREATORS)

    def describe(self):
        picks = self.picks()
        if picks.empty:
            return "No creator fits this budget and these topics."
        lines = [f"Budget Rs {self.budget:,.0f} | {len(picks)} creators | "
                 f"spend Rs {picks['fee'].sum():,.0f} (fees are SIMULATED)",
                 f"Topics: {', '.join(self.categories) or 'all'}",
                 f"Sum of middle estimates, 3-day views: {picks['pred_mid'].sum():,.0f}"]
        for _, r in picks.head(8).iterrows():
            lines.append(f"  {r['creator_id']} | {r['topic']} | Rs {r['fee']:,.0f} | views "
                         f"{r['pred_low']:,.0f} to {r['pred_high']:,.0f} | {r['note']}")
        if len(picks) > 8:
            lines.append(f"  ...and {len(picks) - 8} more")
        left = self.pool()[~self.pool()["creator_id"].isin(picks["creator_id"])]
        if not left.empty:
            best = left.nlargest(1, "value").iloc[0]
            lines.append(f"Given up: {best['creator_id']} (middle estimate "
                         f"{best['pred_mid']:,.0f} views, fee Rs {best['fee']:,.0f})")
        lines.append("What could prove this wrong: ranges are often too narrow "
                     "(72% coverage in our test, target 80%), one viral post can "
                     "dominate, and in our test most-followed creators gave more "
                     "views per rupee.")
        return "\n".join(lines)

    def why_not(self, creator_id):
        found = self.creators[self.creators["creator_id"] == creator_id]
        if found.empty:
            return f"I have no data on {creator_id}."
        r, picks = found.iloc[0], self.picks()
        if creator_id in set(picks["creator_id"]):
            return f"{creator_id} is already in the plan. {r['note']}."
        if r["value"] <= 0:
            return f"{creator_id}: {r['note']}."
        if creator_id in self.excluded:
            return f"You asked me to leave out {creator_id}."
        if self.categories and r["topic"] not in self.categories:
            return f"{creator_id} posts in {r['topic']}, outside the campaign topics."
        if r["fee"] > self.budget * MAX_SHARE:
            return (f"Fee Rs {r['fee']:,.0f} is above the {MAX_SHARE:.0%} "
                    "single-creator limit.")
        others = self.pool()[self.pool()["creator_id"] != creator_id]
        swapped = plan(others, self.budget - r["fee"], MAX_CREATORS - 1)
        change = swapped["pred_mid"].sum() + r["pred_mid"] - picks["pred_mid"].sum()
        return (f"Adding {creator_id} (fee Rs {r['fee']:,.0f}, views {r['pred_low']:,.0f} "
                f"to {r['pred_high']:,.0f}) changes the sum of middle estimates by "
                f"{change:+,.0f} views. Note: {r['note']}.")

    def handle(self, message):
        order = ask_llm(message, {"budget": self.budget, "topics": self.categories})
        if order.get("question"):
            return order["question"]
        action, creator = order.get("action"), order.get("creator_id")
        if order.get("budget") and float(order["budget"]) > 0:
            self.budget = float(order["budget"])
        if action == "new_plan":
            self.categories = [c for c in order.get("categories") or []
                               if c in CATEGORIES.values()]
            self.excluded = set()
        elif action == "exclude" and creator:
            self.excluded.add(creator)
        elif action == "why_not" and creator:
            return self.why_not(creator)
        elif action == "approve":
            self.picks().to_csv(PREDICTIONS.with_name("approved_plan.csv"), index=False)
            return "Plan approved and saved. Nobody was contacted and no money moved."
        elif action not in ("set_budget",):
            return "Tell me your goal, a new budget, a creator to question, or say approve."
        return f"{order.get('summary', '')}\n\n{self.describe()}"


if __name__ == "__main__":
    session = Session()
    print("Tell me your campaign goal. Type quit to stop.")
    while (text := input("\nYou: ").strip()).lower() != "quit":
        if text:
            try:
                print(session.handle(text))
            except RuntimeError as error:
                print(error)