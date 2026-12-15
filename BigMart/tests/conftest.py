from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.baseline import build_pipeline
from src.utils import raw_path


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def train_frame() -> pd.DataFrame:
    return pd.read_csv(raw_path("Train Big Mart.csv"))


@pytest.fixture(scope="session")
def fitted_model_path(tmp_path_factory, train_frame) -> Path:
    sample = train_frame.sample(n=800, random_state=42)
    X = sample.drop(columns=["Item_Outlet_Sales"])
    y = sample["Item_Outlet_Sales"]
    pipeline = build_pipeline(X)
    pipeline.named_steps["model"].set_params(n_estimators=8, n_jobs=1)
    pipeline.fit(X, y)
    path = tmp_path_factory.mktemp("model") / "bigmart_pipeline.joblib"
    joblib.dump(pipeline, path)
    return path


@pytest.fixture
def sample_rows(train_frame) -> pd.DataFrame:
    return train_frame.drop(columns=["Item_Outlet_Sales"]).head(3).copy()

