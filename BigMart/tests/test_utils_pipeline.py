import os

import numpy as np
import pandas as pd

from src.baseline import build_pipeline
from src.utils import clean_frame, raw_path


def test_clean_frame_normalizes_values_and_tolerates_missing_columns():
    raw = pd.DataFrame(
        {
            "Item_Fat_Content": ["LF", "low fat", "reg", "Regular"],
            "Item_Visibility": [0, 0.25, 0.0, np.nan],
        }
    )

    cleaned = clean_frame(raw)

    assert cleaned["Item_Fat_Content"].tolist() == [
        "Low Fat",
        "Low Fat",
        "Regular",
        "Regular",
    ]
    assert cleaned["Item_Visibility"].isna().tolist() == [True, False, True, True]
    pd.testing.assert_frame_equal(clean_frame(pd.DataFrame({"other": [1]})), pd.DataFrame({"other": [1]}))
    assert raw.loc[0, "Item_Fat_Content"] == "LF"


def test_raw_path_is_independent_of_working_directory(tmp_path, monkeypatch):
    expected = raw_path("Train Big Mart.csv")
    monkeypatch.chdir(tmp_path)

    resolved = raw_path("Train Big Mart.csv")

    assert resolved == expected
    assert resolved.is_file()
    assert os.fspath(resolved).endswith("BigMart/data/raw/Train Big Mart.csv")


def test_pipeline_fits_and_predicts_raw_rows(train_frame):
    sample = train_frame.head(240)
    X = sample.drop(columns=["Item_Outlet_Sales"])
    y = sample["Item_Outlet_Sales"]
    pipeline = build_pipeline(X)
    pipeline.named_steps["model"].set_params(n_estimators=5, n_jobs=1)

    pipeline.fit(X, y)
    raw_rows = X.head(4).copy()
    raw_rows.loc[raw_rows.index[0], "Item_Fat_Content"] = "LF"
    raw_rows.loc[raw_rows.index[0], "Item_Visibility"] = 0
    predictions = pipeline.predict(raw_rows)

    assert predictions.shape == (4,)
    assert np.isfinite(predictions).all()

