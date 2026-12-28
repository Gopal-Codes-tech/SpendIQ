# SpendIQ: a creator campaign co-pilot

A manager states a goal and budget in one sentence. SpendIQ proposes whom to back, predicts a low-to-high range of 3-day views, explains the plan, and changes it when asked.

**Live prototype:** https://spendiq-h11z.onrender.com (free hosting: the first load may take a minute)

## System design

```mermaid
flowchart LR
  M[Manager message] --> L[Language model: intent only]
  L --> C[Co-pilot]
  Q[Quantile model: Influencer Intel] --> C
  T[Trend Scout] --> C
  A[Campaign Auditor] --> C
  C --> O[Budget optimiser] --> P[Plan, reasons, approval]
```

The language model turns a message into a small JSON instruction and a one-line restatement. Plan figures are computed by the code. If it is unavailable, a keyword reader takes over. The Auditor outranks the Trend Scout: a flagged creator gets half value and no trend lift.

| File | Role |
|---|---|
| `backend/ml/prepare_data.py` | Download, clean, hide creator names, build features |
| `backend/ml/train_quantile.py` | Train and test the quantile model |
| `backend/agents/optimizer.py` | Allocate the budget; most-followed baseline |
| `backend/agents/signals.py` | Trend Scout, Campaign Auditor, disagreement rule |
| `backend/agents/copilot.py` | Conversation |
| `backend/app.py`, `frontend/copilot.html` | Web app |

## Data

Sloth, G., *YouTube Videos With View Count Time Series*, Zenodo, doi:10.5281/zenodo.14602718, CC BY 4.0. Creator fees are **simulated** (Rs 1,000 per 1,000 usual views, minimum Rs 5,000).

## Run the app

```
pip install -r backend/requirements.txt
cd backend
uvicorn app:app
```
Open http://127.0.0.1:8000. Set `GEMINI_API_KEY` in `backend/.env` for the language model.

## Reproduce the results

From `backend`, in this order:

```
python ml/prepare_data.py        # downloads about 62 MB
python ml/train_quantile.py      # later-post test, baselines, coverage
python agents/tune.py            # valuation rule, chosen on calibration data
python agents/evaluate.py        # plan vs most followed
python agents/signals.py         # agent notes
python agents/llm_baseline.py    # needs an API key; answers can vary
```

`agents/export_demo.py` writes the copy in `backend/data/demo` without titles or video IDs.

## Results in short

The model is roughly level with a creator's recent median on log error, better than the recent average and a language model guess, and its 80% range held 72.4% of results. Its plan got **fewer views per rupee than buying the most-followed creators**. Full tables and limits are in the report.

## Responsible use

Creator names are replaced by IDs and nobody is contacted. Unusual numbers are something to check, not an accusation.