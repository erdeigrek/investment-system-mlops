import pandas as pd
import pytest

from ids.models.inference import predict_returns


class DummyModel:
    def predict(self, X):
        return [0.1] * len(X)


def test_predict_returns_outputs_expected_columns() -> None:
    features = pd.DataFrame(
        {
            "symbol": ["AAPL", "MSFT"],
            "date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "feature_1": [1.0, 2.0],
            "feature_2": [3.0, 4.0],
        }
    )
    artifact = {
        "model": DummyModel(),
        "feature_cols": ["feature_1", "feature_2"],
    }

    result = predict_returns(features, artifact)

    assert list(result.columns) == ["symbol", "date", "predicted_return"]
    assert len(result) == 2
    assert result["predicted_return"].tolist() == [0.1, 0.1]


def test_predict_returns_raises_error_for_missing_features() -> None:
    features = pd.DataFrame(
        {
            "symbol": ["AAPL"],
            "date": pd.to_datetime(["2025-01-01"]),
            "feature_1": [1.0],
        }
    )
    artifact = {
        "model": DummyModel(),
        "feature_cols": ["feature_1", "feature_2"],
    }

    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict_returns(features, artifact)
