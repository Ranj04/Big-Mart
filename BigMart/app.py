# app.py — Interactive Big Mart app (train, evaluate, predict, download submission)
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# Reuse baseline logic
from src.baseline import build_pipeline, load_data
from src.utils import raw_path, processed_path

st.set_page_config(page_title="Big Mart Sales Forecasting", layout="wide")

DEFAULT_TRAIN = "Train Big Mart.csv"
DEFAULT_TEST  = "Test Big Mart.csv"
TARGET = "Item_Outlet_Sales"

@st.cache_data(show_spinner=False)
def read_csv_safely(p: Path) -> pd.DataFrame:
    return pd.read_csv(p)

def get_default_paths():
    train_p = raw_path(DEFAULT_TRAIN)
    test_p  = raw_path(DEFAULT_TEST)
    return train_p, test_p

def compute_cv(pipe, X, y, cv=5):
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import mean_squared_error, make_scorer
    rmse_scorer = make_scorer(lambda yt, yp: mean_squared_error(yt, yp, squared=False), greater_is_better=False)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring=rmse_scorer, n_jobs=-1)
    return scores  # negative RMSE (by scorer convention)

def fit_full(pipe, X, y):
    pipe.fit(X, y)
    return pipe

def get_feature_importance_df(fitted_pipe, X_columns):
    try:
        pre = fitted_pipe.named_steps["pre"]
        model = fitted_pipe.named_steps["model"]

        num_names, cat_names = [], []
        for name, transformer, cols in pre.transformers_:
            if name == "num":
                num_names = list(cols)
            elif name == "cat":
                ohe = transformer.named_steps["onehot"]
                cat_names = list(ohe.get_feature_names_out(cols))

        feature_names = num_names + cat_names
        importances = getattr(model, "feature_importances_", None)
        if importances is None or len(importances) != len(feature_names):
            return pd.DataFrame()
        imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
        imp_df = imp_df.sort_values("importance", ascending=False).head(30).reset_index(drop=True)
        return imp_df
    except Exception:
        return pd.DataFrame()

def make_submission_df(test_df, preds):
    out = pd.DataFrame({"Prediction": preds})
    for col in ["Item_Identifier", "Outlet_Identifier"]:
        if col in test_df.columns:
            out[col] = test_df[col].values
    cols = [c for c in ["Item_Identifier", "Outlet_Identifier"] if c in out.columns] + [c for c in out.columns if c == "Prediction"]
    out = out[cols] if cols else out
    return out

st.title("🛒 Big Mart Sales Forecasting")
st.caption("Interactively train, evaluate, and generate predictions. Uses the same pipeline as `src/baseline.py`.")

with st.sidebar:
    st.header("Data sources")
    use_defaults = st.toggle("Use default files in data/raw/", value=True)
    uploaded_train = None
    uploaded_test = None
    if not use_defaults:
        uploaded_train = st.file_uploader("Upload TRAIN CSV", type=["csv"])
        uploaded_test  = st.file_uploader("Upload TEST CSV (optional)", type=["csv"])

    st.header("Training")
    cv_folds = st.slider("Cross-validation folds", min_value=3, max_value=10, value=5, step=1)
    n_estimators = st.slider("RandomForest trees", min_value=100, max_value=800, value=300, step=50)

    st.header("Actions")
    do_train = st.button("▶️ Train & Evaluate")
    do_submit = st.button("📤 Generate Test Predictions")

# Load data
if use_defaults:
    train_path, test_path = get_default_paths()
    if not train_path.exists():
        st.warning(f"Training CSV not found at {train_path}. Put `{DEFAULT_TRAIN}` in `data/raw/` or upload a file from the sidebar.")
        st.stop()
    df = load_data()
else:
    if uploaded_train is None:
        st.info("Upload a training CSV to continue.")
        st.stop()
    df = pd.read_csv(uploaded_train)

if TARGET not in df.columns:
    st.error(f"Target column `{TARGET}` not found in training data.")
    st.stop()

y = df[TARGET]
X = df.drop(columns=[TARGET])

pipe = build_pipeline(X)
try:
    pipe.named_steps["model"].set_params(n_estimators=n_estimators)
except Exception:
    pass

st.subheader("Training data preview")
st.dataframe(df.head(10), use_container_width=True)
st.write(f"Rows: **{len(df):,}**, Features (X): **{X.shape[1]}**, Target: `{TARGET}`")

if do_train:
    with st.spinner("Running cross-validation..."):
        scores = compute_cv(pipe, X, y, cv=cv_folds)
    mean_rmse = -scores.mean()
    std_rmse = scores.std()
    st.success(f"CV RMSE: **{mean_rmse:.4f} ± {std_rmse:.4f}**  (lower is better)")
    st.write("Fold scores (negative RMSE):", [f"{s:.4f}" for s in scores])

    with st.spinner("Fitting model on full training set..."):
        fitted = fit_full(pipe, X, y)
    st.session_state["fitted_model"] = fitted
    st.session_state["feature_columns"] = X.columns.tolist()

    imp_df = get_feature_importance_df(fitted, X.columns)
    if not imp_df.empty:
        st.subheader("Top features")
        st.bar_chart(imp_df.set_index("feature")["importance"])

if do_submit:
    if "fitted_model" not in st.session_state:
        st.warning("Train the model first.")
    else:
        if use_defaults:
            if not test_path.exists():
                st.warning(f"Test CSV not found at {test_path}. Put `{DEFAULT_TEST}` in `data/raw/` or upload one.")
                st.stop()
            test_df = read_csv_safely(test_path)
        else:
            if uploaded_test is None:
                st.warning("Upload a test CSV (right sidebar).")
                st.stop()
            test_df = pd.read_csv(uploaded_test)

        fitted = st.session_state["fitted_model"]

        if "Item_Fat_Content" in test_df.columns:
            test_df["Item_Fat_Content"] = (test_df["Item_Fat_Content"]
                                           .replace({"LF":"Low Fat","low fat":"Low Fat","reg":"Regular"}))
        if "Item_Visibility" in test_df.columns:
            test_df.loc[test_df["Item_Visibility"] == 0, "Item_Visibility"] = np.nan

        preds = fitted.predict(test_df)
        sub_df = make_submission_df(test_df, preds)

        st.subheader("Submission preview")
        st.dataframe(sub_df.head(20), use_container_width=True)

        out_path = processed_path("bigmart_submission.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sub_df.to_csv(out_path, index=False)
        st.success(f"Saved: {out_path}")

        csv_bytes = sub_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", data=csv_bytes, file_name="bigmart_submission.csv", mime="text/csv")
