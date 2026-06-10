import joblib
from pathlib import Path
import pandas as pd

model = joblib.load(
    Path(__file__).resolve().parents[2] / "results" / "best_model.joblib"
)


def get_recommendations(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    feature_cols = model["feature_cols"]

    mask = df[feature_cols].notna().all(axis=1)
    df["score"] = float("nan")
    df.loc[mask, "score"] = model["model"].predict(df.loc[mask, feature_cols])
    return df[["symbol", "score"]].sort_values("score", ascending=False)
