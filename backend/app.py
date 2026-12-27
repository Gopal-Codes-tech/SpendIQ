"""Web server for the co-pilot. From the backend folder:  uvicorn app:app"""
import copy
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND / "agents"))
from copilot import Session  # noqa: E402

app = FastAPI(title="SpendIQ co-pilot")
BASE = Session()   # loads data and agent signals once
SESSIONS = {}      # one plan per browser tab (kept in memory)
COLUMNS = ["creator_id", "topic", "fee", "pred_low", "pred_mid", "pred_high", "note"]


class Message(BaseModel):
    session: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=500)


@app.get("/")
def page():
    return FileResponse(BACKEND.parent / "frontend" / "copilot.html")


@app.post("/api/chat")
def chat(message: Message):
    if message.session not in SESSIONS:
        if len(SESSIONS) >= 100:
            SESSIONS.pop(next(iter(SESSIONS)))
        session = copy.copy(BASE)
        session.categories, session.excluded, session.started = [], set(), False
        SESSIONS[message.session] = session
    session = SESSIONS[message.session]
    try:
        reply = session.handle(message.text)
    except RuntimeError as error:
        return {"reply": str(error), "plan": None}
    # A full plan is drawn as a table, so keep only the first line in the chat.
    if "\nBudget Rs" in reply:
        session.started = True
        reply = reply.split("\n")[0] + " I updated the plan."
    plan = None
    if session.started:
        picks = session.picks()
        plan = {"budget": session.budget, "spend": float(picks["fee"].sum()),
                "topics": session.categories,
                "rows": picks[COLUMNS].to_dict("records")}
        pool = session.pool()
        left = pool[~pool["creator_id"].isin(picks["creator_id"])].nlargest(3, "value")
        flagged = session.creators["note"].str.contains("unusual|brand-safety").sum()
        plan["given_up"] = left[COLUMNS].to_dict("records")
        plan["why"] = (
            f"These {len(picks)} creators give the highest total of middle estimates, "
            f"after agent adjustments, within the budget, a limit of 25 creators and a 20% cap per "
            f"creator. Campaign Auditor marked {flagged} creators in the data: unusual "
            "numbers count for half, sensitive titles are left out. Trend Scout gives "
            "a small lift to rising topics, never to flagged creators.")
    return {"reply": reply, "plan": plan}