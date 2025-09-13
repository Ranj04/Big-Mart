import os, io, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "bigmart_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "bigmart_metadata.json"
TARGET = "Item_Outlet_Sales"

ALLOWED_ORIGINS = [o.strip() for o in os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:8080,http://127.0.0.1:8080,https://localhost,https://127.0.0.1"
).split(",") if o.strip()]

app = FastAPI(title="Big Mart API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_meta = None

def _load_model():
    global _model, _meta
    if not MODEL_PATH.exists():
        raise RuntimeError("Model file not found. Run:  python -m src.train_and_save")
    _model = joblib.load(MODEL_PATH)
    _meta = json.loads(METADATA_PATH.read_text()) if METADATA_PATH.exists() else {}

@app.on_event("startup")
def startup():
    _load_model()

@app.get("/health")
def health():
    if _model is None:
        return JSONResponse({"ok": False, "error": "model_not_loaded"}, status_code=503)
    return {"ok": True, "meta": _meta}

@app.get("/v1/schema")