# Big Mart Sales Forecasting (Regression)
Predict per-item, per-outlet sales (`Item_Outlet_Sales`) from product attributes (Item_Weight, Item_Fat_Content, Item_Type, Item_Visibility, Item_MRP) and outlet metadata (Outlet_Identifier, Outlet_Establishment_Year, Outlet_Size, Outlet_Location_Type, Outlet_Type).

The model is a scikit-learn Pipeline: a cleanup step (fat-content labels, zero visibility treated as missing), median/most-frequent imputation, scaling and one-hot encoding, then a RandomForestRegressor. It is evaluated with 5-fold cross-validation on RMSE.

All commands below run from this `BigMart/` folder.

## Data
The original CSVs are tracked in `data/raw/`:
- `data/raw/Train Big Mart.csv`
- `data/raw/Test Big Mart.csv`

Paths are resolved from the code, so scripts work from any working directory.

## Setup
Needs Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt    # runtime: model, CLI, Streamlit, API
pip install -r requirements-dev.txt  # optional: pytest, httpx, jupyter, gradio
```

`scripts/setup_env.sh` (macOS/Linux) and `scripts/setup_env.ps1` (Windows) do the same with wheel-only installs. `requirements.lock` holds the full resolved set.

## Train and evaluate
```bash
python -m src.baseline        # 5-fold CV, writes data/processed/baseline_predictions.csv
python submit.py              # fits on train, writes data/processed/bigmart_submission.csv
python -m src.train_and_save  # writes models/bigmart_pipeline.joblib + models/bigmart_metadata.json (used by the API)
```

## CLI
```bash
python cli.py cv --folds 5
python cli.py predict --input "data/raw/Test Big Mart.csv" --output reports/bigmart_submission.csv
```
`--output` defaults to `data/processed/bigmart_submission.csv`; missing folders are created.

## Streamlit app
```bash
streamlit run app.py
```
Uses the CSVs in `data/raw/` by default, or uploaded files. "Train & Evaluate" runs cross-validation and shows feature importances; "Generate Test Predictions" writes `data/processed/bigmart_submission.csv` and offers it as a download.

## API (FastAPI)
```bash
python -m src.train_and_save           # the API needs a trained model
uvicorn api.main:app --reload --port 8000
```

Endpoints:
- `GET /health`: `{"ok": true, "meta": {...}}`, or 503 when no model is loaded
- `GET /v1/schema`: required columns and input limits
- `POST /v1/predict-csv`: multipart upload (field `file`); returns a CSV with `Item_Identifier`, `Outlet_Identifier` (when present) and `Prediction`
- `POST /v1/predict-json`: JSON array of row objects (or `{"rows": [...]}`); returns `{"count": n, "predictions": [...]}`

Inputs are validated: required columns must be present, numeric columns must be numeric, and request bodies and row counts are capped (the body cap applies before the body is parsed). Predict endpoints are rate limited per connecting IP; behind a reverse proxy that is the proxy's address, so all clients share one limit.

Environment variables:
| Variable | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | `http://localhost:8080`, `http://127.0.0.1:8080`, `http://localhost:5173`, `http://127.0.0.1:5173`, `https://localhost`, `https://127.0.0.1` | Comma-separated CORS origins; covers the local `web/` and `web-next/` dev servers |
| `MODEL_PATH` | `models/bigmart_pipeline.joblib` | Model file to load |
| `MAX_UPLOAD_BYTES` | `5242880` (5 MB) | CSV upload size cap |
| `MAX_CSV_ROWS` | `20000` | Row cap for predict-csv |
| `MAX_JSON_ROWS` | `1000` | Row cap for predict-json |
| `RATE_LIMIT_PER_MINUTE` | `60` | Predict requests per client IP per minute |

## Docker
The image trains the model during the build, so it starts with `models/bigmart_pipeline.joblib` in place.
```bash
docker build -t bigmart:latest .
docker run --rm -p 8000:8000 -e ALLOWED_ORIGINS="http://localhost:5173" bigmart:latest
curl http://localhost:8000/health
```
The container listens on `$PORT` if set, otherwise 8000.

## Frontends
Both call `/health` and `/v1/predict-csv`; web-next also calls `/v1/predict-json`. For a deployed frontend, add its origin to the API's `ALLOWED_ORIGINS`.

### Static page (`web/`)
Plain HTML/JS. Serve it locally with `python -m http.server 8080 --directory web`, or deploy it to Netlify (`netlify.toml` publishes `web/`). Set the API Base URL in the page.

### Next.js (`web-next/`)
Needs Node 20.9 or newer.
```bash
cd web-next
cp .env.local.example .env.local   # optional; you can also set the API Base URL in the UI
npm ci
npm run dev                        # http://localhost:5173
npm run build && npm start         # production build
npm run lint
```

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
The tests train a small model on a sample of the training data, so they don't need `models/`.

## Deploy
- **API (Render):** `render.yaml` defines a Docker web service rooted at `BigMart/` with health check `/health`. The Docker build trains the model. Set `ALLOWED_ORIGINS` to your frontend URL(s); the values in `render.yaml` are placeholders.
- **Static site (Netlify or GitHub Pages):** publish `web/`, then set the API Base URL in the page to your API domain.
