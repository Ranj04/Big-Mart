# Big Mart Sales Forecasting (Regression)
Predict per-item, per-outlet sales (`Item_Outlet_Sales`) using classic Big Mart features (item attributes, outlet meta, visibility, etc.).

## Data layout (put these files here)
Place the original CSVs in `data/raw/`:
- `Train Big Mart.csv`
- `Test Big Mart.csv`

> If your files have slightly different names, adjust `src/baseline.py` paths or rename the files to match.

## Quickstart
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python -m src.baseline
```

## CLI

- python cli.py cv --folds 5
- python cli.py predict --input "data/raw/Test Big Mart.csv" --output "reports/bigmart_submission.csv"

## Run

- uvicorn api.main:app --reload --port 8000

## Docker

- docker build -t bigmart:latest .
- docker run --rm -p 8501:8501 -v "$(pwd)/data:/app/data" bigmart:latest

## What this project does
Predicts per-item, per-outlet sales (`Item_Outlet_Sales`) using product attributes (Item_Weight, Item_Fat_Content, Item_Type, Item_Visibility) and outlet metadata (Outlet_Size, Outlet_Location_Type, Outlet_Type, etc.). The baseline uses a scikit-learn Pipeline (impute numerics, one-hot categoricals) and RandomForestRegressor, evaluated via 5-fold CV with RMSE.

## How to use (quickstart)
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
python -m src.baseline         # run CV
python submit.py               # write reports/bigmart_submission.csv if test CSV present
streamlit run app.py           # interactive UI

## Deploy
- **API (Render):** Connect GitHub repo → "New Web Service" from `render.yaml`. Set `ALLOWED_ORIGINS` to your static site URL(s). After first deploy, run training locally (`python -m src.train_and_save`) and commit/push the resulting `models/bigmart_pipeline.joblib` so the container has it. Alternatively host the model artifact in cloud storage and download at startup.
- **Static Site (Netlify or GitHub Pages):** Point Netlify to the repo with `publish = web/`. In the page, set the API Base URL to your Render domain (e.g., `https://bigmart-api.onrender.com`).

## Next.js Frontend (web-next)

### Local run
```bash
cd web-next
cp .env.local.example .env.local   # optional; you can also set the API Base URL in the UI
npm i
npm run dev
# Visit http://localhost:5173 and set API Base URL to http://localhost:8000 (your FastAPI)
