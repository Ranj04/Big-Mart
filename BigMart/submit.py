import pandas as pd
import numpy as np
from pathlib import Path
from src.baseline import load_data, build_pipeline
from src.utils import raw_path, processed_path

TARGET = "Item_Outlet_Sales"
DEFAULT_TEST = "Test Big Mart.csv"

def main():
    df = load_data()
    if TARGET not in df.columns:
        raise ValueError(f"Target '{TARGET}' not found in training CSV")
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    pipe = build_pipeline(X)
    pipe.fit(X, y)

    test_csv = raw_path(DEFAULT_TEST)
    if not test_csv.exists():
        print(f"Test file not found at: {test_csv}")
        return

    test_df = pd.read_csv(test_csv)
    # Cleanup (fat-content labels, zero visibility) runs inside the pipeline.

    preds = pipe.predict(test_df)
    out = pd.DataFrame({"Prediction": preds})
    for col in ["Item_Identifier", "Outlet_Identifier"]:
        if col in test_df.columns:
            out[col] = test_df[col].values
    cols = [c for c in ["Item_Identifier", "Outlet_Identifier"] if c in out.columns] + [c for c in out.columns if c == "Prediction"]
    out = out[cols] if cols else out

    out_path = processed_path("bigmart_submission.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote submission to: {out_path}")

if __name__ == "__main__":
    main()
