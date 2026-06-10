from pathlib import Path
import sys
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
import joblib
import json


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
sentiment_path = ROOT / "data" / "processed" / "sentiment_data.parquet"


from investment_system.pipelines.make_dataset import make_dataset
from investment_system.targets.make_log_return_target import (
    make_log_return_target,
)

sys.path.insert(0, str(ROOT / "scripts"))
from compare_ml_baseline import build_feature_cols


def load_data(file_name: str):
    return pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / file_name)


def main():
    df_prices = load_data("raw/prices.parquet")
    df = make_dataset(df_prices, (20, 60, 120, 180, 252), sentiment_path)
    df = make_log_return_target(df, horizon=20)

    feature_cols = build_feature_cols(
        (20, 60, 120, 180, 252), mode="momentum_plus_high", use_sentiment=True
    )
    target_col = "target_log_ret_20d"

    df_train = df[df["date"] < "2024-01-01"].copy()
    df_train_clean = df_train[["symbol", "date"] + feature_cols + [target_col]].dropna()

    model = LinearRegression()
    model.fit(df_train_clean[feature_cols], df_train_clean[target_col])

    last_features = (
        df[["symbol", "date"] + feature_cols]
        .dropna(subset=feature_cols)
        .sort_values("date")
        .groupby("symbol")
        .last()
        .reset_index()
    )

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    last_features.to_parquet(out_dir / "latest_features.parquet")

    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "trained_until": str(df_train_clean["date"].max().date()),
    }
    joblib.dump(artifact, out_dir / "best_model.joblib")

    print(f"Model wytrenowany na {len(df_train_clean):,} wierszach")
    print(f"Danych do: {artifact['trained_until']}")
    print(f"Spółek w last_features: {len(last_features)}")


if __name__ == "__main__":
    main()
