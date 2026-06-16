from pathlib import Path

import joblib
import pandas as pd


def load_model_artifact(path: Path) -> dict:
    """Load trained model from a disk"""
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    artifact = joblib.load(path)

    if not isinstance(artifact, dict):
        raise ValueError("Model artifact must be a dictionary.")

    if "model" not in artifact:
        raise ValueError("Model artifact is missing required key: 'model'.")

    if "feature_cols" not in artifact:
        raise ValueError("Model artifact is missing required key: 'feature_cols'.")
    return artifact


def predict_returns(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Predict expected returns using trained model"""
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]

    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    mask = df[feature_cols].notna().all(axis=1)
    results = df.copy()
    results["predicted_return"] = pd.NA

    results.loc[mask, "predicted_return"] = model.predict(df.loc[mask, feature_cols])
    output_cols = []
    if "symbol" in results.columns:
        output_cols.append("symbol")

    if "date" in results.columns:
        output_cols.append("date")

    output_cols.append("predicted_return")

    return results[output_cols]
