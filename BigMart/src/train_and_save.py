import hashlib, json, time
from pathlib import Path
import joblib
import pandas as pd
from .baseline import load_data, build_pipeline

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "bigmart_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "bigmart_metadata.json"
TARGET = "Item_Outlet_Sales"

def hash_columns(cols):
    m = hashlib.sha256()
    for c in cols:
        m.update(c.encode("utf-8"))
    return m.hexdigest()[:12]

def main():
    df = load_data()
    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found in training CSV.")
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    pipe = build_pipeline(X)
    pipe.fit(X, y)
    joblib.dump(pipe, MODEL_PATH)

    meta = {
        "trained_at": int(time.time()),
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "feature_hash": hash_columns(list(X.columns)),
        "target": TARGET,
        "model_path": str(MODEL_PATH),
        "sklearn": pipe.__class__.__module__,
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Saved model → {MODEL_PATH}")
    print(f"Saved metadata → {METADATA_PATH}")

if __name__ == "__main__":
    main()
