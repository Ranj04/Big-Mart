# Big-Mart

Big Mart sales forecasting (regression on `Item_Outlet_Sales`). Everything lives in [`BigMart/`](BigMart/):

- `src/`, `cli.py`, `submit.py`: scikit-learn RandomForest pipeline, cross-validation and submission files
- `app.py`: Streamlit app to train, evaluate and download predictions
- `api/`: FastAPI service (`/health`, `/v1/schema`, `/v1/predict-csv`, `/v1/predict-json`), with a Dockerfile and `render.yaml`
- `web/`: static HTML page (Netlify) that calls the API
- `web-next/`: Next.js frontend that calls the API
- `data/raw/`: the Train and Test CSVs

See [`BigMart/README.md`](BigMart/README.md) for setup and run steps.
