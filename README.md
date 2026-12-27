# SpendIQ — AI Creator Campaign Intelligence

SpendIQ is a prototype campaign-planning dashboard with three specialist modules:
Trend Scout, Influencer Intel, and Campaign Auditor.

## Current implementation

- Campaign Planner API builds a creator shortlist from `backend/data/creators.csv`.
- Influencer Intel attempts to use the saved Random Forest model. If it cannot load, the planner explicitly falls back to each creator's historical average.
- Campaign Auditor screens engagement metrics using transparent heuristics.
- Trend Scout can be included when the user supplies 4–8 weekly interest scores.
- Budget allocation uses **simulated creator fees**, not market quotes.
- Post Performance Lab generates 480 clearly labelled synthetic post records and trains 10th/50th/90th percentile Gradient Boosting models.
- `POST /api/ml/benchmark` reports holdout interval coverage and MAE on the synthetic demo dataset.
- `POST /api/ml/predict-post` returns a demo point prediction and a model-estimated 10th–90th percentile range.
- The browser UI displays the plan and offers a demo-only approval state. It does not contact creators or transfer money.

## Important data limitations

The included `creators.csv` contains 12 synthetic/demo creator records. It is not a real YouTube/Instagram dataset and must not be described as verified public creator data. The 480 post-level records in `demo_posts_synthetic.csv` are generated for demonstration from those profiles; they are not observed posts. Predictions, interval coverage, and rankings are experimental. The 80% interval is not calibrated for real creators. Combined views are not unique reach, since audience overlap is unknown. Audit signals are not proof of fraud.

## Run on Windows PowerShell

Open two terminals.

### 1. Backend

```powershell
cd "C:\path\to\SpendIQ\backend"
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn main:app --reload
```

API docs: http://127.0.0.1:8000/docs

### 2. Frontend

Open the `frontend` folder in VS Code and run `index.html` with Live Server. The default URL should be http://127.0.0.1:5500/frontend/.

If Live Server uses another port, add that origin to `allow_origins` in `backend/main.py`.

## Test the campaign endpoint

In Swagger (`/docs`), open `POST /api/campaign/analyze` and try:

```json
{
  "goal": "College students ke liye sunscreen launch",
  "budget": 1000000,
  "max_creators": 5,
  "trend_scores": [30, 38, 45, 58]
}
```

The trend scores are optional. They must be 4–8 values between 0 and 100.

## Phase 2: Post Performance Lab

1. Start backend and frontend as described above.
2. On the dashboard, scroll to **Post Performance Lab** and click **Run Model Benchmark**.
3. The app reports train/test sizes, 10th–90th percentile interval coverage, and test MAE.
4. The bundled `demo_posts_synthetic.csv` has 480 generated rows (12 creator profiles × 40 posts).
5. Treat all results as synthetic-demo-only. Do not present the displayed coverage as real-world accuracy.

## Next roadmap

1. Add temporal backtesting and compare against historical-average and follower-count baselines.
2. Support imports of appropriately authorized/usable post-level datasets.
3. Add a conversational campaign editor with revision history and server-side approval persistence.
4. Add reports and richer brand-safety review.

## Project structure

```text
SpendIQ/
├── frontend/
│   ├── index.html
│   ├── css/
│   ├── js/
│   └── trends.html
└── backend/
    ├── main.py
    ├── agents/
    │   ├── campaign_planner.py
    │   ├── campaign_auditor.py
    │   └── trend_scout.py
    ├── data/creators.csv
    └── ml/
        └── post_performance.py
```
