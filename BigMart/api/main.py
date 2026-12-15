"""FastAPI service for Big Mart sales predictions."""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


MODEL_PATH = _project_path(
    os.environ.get("MODEL_PATH", "models/bigmart_pipeline.joblib")
)
METADATA_NAME = "bigmart_metadata.json"  # read from the model file's folder
TARGET = "Item_Outlet_Sales"

NUMERIC_COLUMNS = ["Item_Weight", "Item_Visibility", "Item_MRP"]
CATEGORICAL_COLUMNS = [
    "Item_Fat_Content",
    "Item_Type",
    "Outlet_Identifier",
    "Outlet_Establishment_Year",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
]
ID_COLUMNS = ["Item_Identifier", "Outlet_Identifier"]
REQUIRED_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_CSV_ROWS = 20_000
DEFAULT_MAX_JSON_ROWS = 1_000
DEFAULT_RATE_LIMIT_PER_MINUTE = 60
UPLOAD_CHUNK_BYTES = 64 * 1024
MULTIPART_OVERHEAD_BYTES = 16 * 1024
RATE_LIMIT_MAX_CLIENTS = 10_000

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS",
        (
            "http://localhost:8080,http://127.0.0.1:8080,"
            "http://localhost:5173,http://127.0.0.1:5173,"
            "https://localhost,https://127.0.0.1"
        ),
    ).split(",")
    if origin.strip()
]

logger = logging.getLogger(__name__)
_model = None
_meta: dict[str, Any] = {}
_rate_requests: defaultdict[str, deque[float]] = defaultdict(deque)
_rate_lock = threading.Lock()


def _positive_env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", name, value, default)
        return default
    if parsed < 1:
        logger.warning("%s must be positive; using %d", name, default)
        return default
    return parsed


def _load_model() -> None:
    """Load the model, leaving the service available to report a useful 503."""
    global _model, _meta
    _model = None
    _meta = {}
    if not MODEL_PATH.is_file():
        logger.error(
            "Model file not found at %s. Run: python -m src.train_and_save",
            MODEL_PATH,
        )
        return
    try:
        _model = joblib.load(MODEL_PATH)
        metadata_path = MODEL_PATH.parent / METADATA_NAME
        if metadata_path.is_file():
            _meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        _model = None
        _meta = {}
        logger.exception("Could not load model from %s", MODEL_PATH)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_model()
    yield




def _require_model():
    if _model is None:
        raise HTTPException(status_code=503, detail="model_not_loaded")
    return _model


RATE_LIMIT_OVERFLOW_KEY = "__overflow__"
PREDICT_PATH_PREFIX = "/v1/predict"


def _allow_request(client_ip: str) -> bool:
    """Sliding one-minute window per client IP. Returns False when over the limit."""
    limit = _positive_env_int(
        "RATE_LIMIT_PER_MINUTE", DEFAULT_RATE_LIMIT_PER_MINUTE
    )
    now = time.monotonic()
    cutoff = now - 60.0
    with _rate_lock:
        if client_ip not in _rate_requests and len(_rate_requests) >= RATE_LIMIT_MAX_CLIENTS:
            # Drop clients with no requests in the current window.
            for ip in [k for k, v in _rate_requests.items() if not v or v[-1] <= cutoff]:
                del _rate_requests[ip]
            if len(_rate_requests) >= RATE_LIMIT_MAX_CLIENTS:
                # Table still full: new clients share one bucket, so memory stays bounded.
                client_ip = RATE_LIMIT_OVERFLOW_KEY
        timestamps = _rate_requests[client_ip]
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()
        if len(timestamps) >= limit:
            return False
        timestamps.append(now)
        return True


def _max_request_body_bytes() -> int:
    return (
        _positive_env_int("MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)
        + MULTIPART_OVERHEAD_BYTES
    )


class PredictGuardMiddleware:
    """Rate-limit and cap the body of predict requests before FastAPI parses them.

    FastAPI reads and parses multipart/JSON bodies before the endpoint runs, so
    limits checked inside the endpoint come too late. This reads at most
    MAX_UPLOAD_BYTES (+ multipart overhead) from the socket, including chunked
    bodies without a Content-Length, then replays the buffered body to the app.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or not scope["path"].startswith(PREDICT_PATH_PREFIX)
        ):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        if not _allow_request(client[0] if client else "unknown"):
            response = JSONResponse(
                {"detail": "rate_limit_exceeded"},
                status_code=429,
                headers={"Retry-After": "60"},
            )
            await response(scope, receive, send)
            return

        limit = _max_request_body_bytes()
        too_large = JSONResponse(
            {
                "detail": "upload too large: maximum is "
                f"{_positive_env_int('MAX_UPLOAD_BYTES', DEFAULT_MAX_UPLOAD_BYTES)} bytes"
            },
            status_code=413,
        )
        for name, value in scope.get("headers", []):
            if name == b"content-length" and value.isdigit() and int(value) > limit:
                await too_large(scope, receive, send)
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > limit:
                await too_large(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


app = FastAPI(title="Big Mart API", version="1.0.0", lifespan=lifespan)
# Added first so CORS (added last, outermost) also covers its 413/429 replies.
app.add_middleware(PredictGuardMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _validate_frame(frame: pd.DataFrame, *, row_limit: int) -> pd.DataFrame:
    if frame.empty:
        raise HTTPException(status_code=400, detail="input contains no rows")
    if len(frame) > row_limit:
        raise HTTPException(
            status_code=413,
            detail=f"row limit exceeded: maximum is {row_limit}",
        )

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"error": "missing_required_columns", "columns": missing},
        )

    frame = frame.drop(columns=[TARGET], errors="ignore").copy()
    invalid_columns: list[str] = []
    for column in NUMERIC_COLUMNS:
        original = frame[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        invalid |= converted.notna() & ~np.isfinite(converted)
        if invalid.any():
            invalid_columns.append(column)
        else:
            frame[column] = converted

    if invalid_columns:
        raise HTTPException(
            status_code=422,
            detail={"error": "non_numeric_values", "columns": invalid_columns},
        )
    return frame


def _predict(frame: pd.DataFrame) -> np.ndarray:
    model = _require_model()
    try:
        predictions = np.asarray(model.predict(frame), dtype=float)
    except Exception as exc:
        logger.info("Prediction rejected: %s", exc)
        raise HTTPException(
            status_code=422, detail=f"prediction failed: {exc}"
        ) from exc
    if predictions.ndim != 1 or len(predictions) != len(frame):
        raise HTTPException(status_code=422, detail="model returned invalid predictions")
    return predictions


@app.get("/health")
def health():
    if _model is None:
        return JSONResponse(
            {"ok": False, "error": "model_not_loaded"}, status_code=503
        )
    return {"ok": True, "meta": _meta}


@app.get("/v1/schema")
def schema():
    return {
        "required": {
            "numeric": NUMERIC_COLUMNS,
            "categorical": CATEGORICAL_COLUMNS,
        },
        "optional": {"passthrough_ids": ID_COLUMNS},
        "target": TARGET,
        "limits": {
            "max_upload_bytes": _positive_env_int(
                "MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES
            ),
            "max_csv_rows": _positive_env_int("MAX_CSV_ROWS", DEFAULT_MAX_CSV_ROWS),
            "max_json_rows": _positive_env_int("MAX_JSON_ROWS", DEFAULT_MAX_JSON_ROWS),
            "rate_limit_per_minute": _positive_env_int(
                "RATE_LIMIT_PER_MINUTE", DEFAULT_RATE_LIMIT_PER_MINUTE
            ),
        },
    }


@app.post("/v1/predict-csv")
async def predict_csv(request: Request, file: UploadFile = File(...)):
    _require_model()
    max_bytes = _positive_env_int("MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"upload too large: maximum is {max_bytes} bytes",
            )
        chunks.append(chunk)

    raw = b"".join(chunks)
    if not raw:
        raise HTTPException(status_code=400, detail="uploaded CSV is empty")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8") from exc
    try:
        frame = pd.read_csv(io.StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid CSV: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid CSV: {exc}") from exc

    frame = _validate_frame(
        frame,
        row_limit=_positive_env_int("MAX_CSV_ROWS", DEFAULT_MAX_CSV_ROWS),
    )
    predictions = _predict(frame)
    output = pd.DataFrame(index=frame.index)
    for column in ID_COLUMNS:
        if column in frame.columns:
            output[column] = frame[column].to_numpy()
    output["Prediction"] = predictions
    stream = io.BytesIO(output.to_csv(index=False).encode("utf-8"))
    return StreamingResponse(
        stream,
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="bigmart_predictions.csv"'
        },
    )


@app.post("/v1/predict-json")
def predict_json(request: Request, payload: Any = Body(...)):
    _require_model()
    rows = payload.get("rows") if isinstance(payload, dict) and "rows" in payload else payload
    if not isinstance(rows, list):
        raise HTTPException(
            status_code=422,
            detail="JSON body must be an array of row objects or {'rows': [...]}",
        )
    if not rows:
        raise HTTPException(status_code=400, detail="input contains no rows")
    if any(not isinstance(row, dict) for row in rows):
        raise HTTPException(status_code=422, detail="every row must be a JSON object")
    max_rows = _positive_env_int("MAX_JSON_ROWS", DEFAULT_MAX_JSON_ROWS)
    if len(rows) > max_rows:
        raise HTTPException(
            status_code=413,
            detail=f"row limit exceeded: maximum is {max_rows}",
        )
    frame = _validate_frame(pd.DataFrame.from_records(rows), row_limit=max_rows)
    predictions = _predict(frame)
    return {"count": len(predictions), "predictions": predictions.tolist()}
