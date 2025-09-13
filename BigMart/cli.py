import argparse
import pandas as pd
from src.baseline import load_data, build_pipeline
from src.utils import raw_path, processed_path

TARGET = "Item_Outlet_Sales"

def cmd_cv(args):
    df = load_data()
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    pipe = build_pipeline(X)

    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import mean_squared_error, make_scorer
    rmse = make_scorer(lambda yt, yp: mean_squared_error(yt, yp, squared=False), greater_is_better=False)
    scores = cross_val_score(pipe, X, y, cv=args.folds, scoring=rmse, n_jobs=-1)
    print(f"CV RMSE: {-scores.mean():.4f} ± {scores.std():.4f}")

def cmd_predict(args):
    df = load_data()
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    pipe = build_pipeline(X).fit(X, y)

    test_df = pd.read_csv(args.input)
    if "Item_Fat_Content" in test_df.columns:
        test_df["Item_Fat_Content"] = (test_df["Item_Fat_Content"]
                                       .replace({"LF":"Low Fat","low fat":"Low Fat","reg":"Regular"}))
    if "Item_Visibility" in test_df.columns:
        test_df.loc[test_df["Item_Visibility"] == 0, "Item_Visibility"] = None

    preds = pipe.predict(test_df)
    out = pd.DataFrame({"Prediction": preds})
    for col in ["Item_Identifier", "Outlet_Identifier"]:
        if col in test_df.columns:
            out[col] = test_df[col].values
    cols = [c for c in ["Item_Identifier", "Outlet_Identifier"] if c in out.columns] + [c for c in out.columns if c == "Prediction"]
    out = out[cols] if cols else out
    out.to_csv(args.output, index=False)
    print(f"Wrote: {args.output}")

if __name__ == "__main__":
    p = argparse.ArgumentParser("bigmart")
    sub = p.add_subparsers(required=True)

    p_cv = argparse.ArgumentParser(add_help=False)
    s1 = sub.add_parser("cv", parents=[p_cv], help="Run cross-validation")
    s1.add_argument("--folds", type=int, default=5)
    s1.set_defaults(func=cmd_cv)

    p_pred = argparse.ArgumentParser(add_help=False)
    s2 = sub.add_parser("predict", parents=[p_pred], help="Predict on a CSV")
    s2.add_argument("--input", required=True)
    s2.add_argument("--output", default=str(processed_path("bigmart_submission.csv")))
    s2.set_defaults(func=cmd_predict)

    args = p.parse_args()
    args.func(args)