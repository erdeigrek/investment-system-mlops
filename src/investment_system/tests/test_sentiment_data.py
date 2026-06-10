from investment_system.ingestion.sentiment_data import get_daily_sentiment
import numpy as np
import pandas as pd

df = pd.DataFrame(
    {
        "symbol": ["AAPL"] * 3,
        "date": ["2022-01-01"] * 3,
        "sentiment_score": [0.11, -0.93, 0.62],
    }
)
df2 = pd.DataFrame(
    {
        "symbol": ["AAPL"] * 3 + ["NVDA"] * 3,
        "date": ["2022-01-01"] * 3 + ["2022-01-01"] * 2 + ["2022-01-02"],
        "sentiment_score": [0.11, -0.93, 0.62] + [0.71, -0.23, 0.43],
    }
)


def test_daily_sentiment_single_ticker():
    daily_sentiment = get_daily_sentiment(df)
    assert len(daily_sentiment) == 1
    assert np.isclose(
        daily_sentiment["sentiment_score"].iloc[0], np.mean([0.11, -0.93, 0.62])
    )


def test_daily_sentiment_two_tickers():
    daily_sentiment = get_daily_sentiment(df2)
    assert len(daily_sentiment) == 3
    assert np.isclose(
        daily_sentiment[
            (daily_sentiment["symbol"] == "NVDA")
            & (daily_sentiment["date"] == "2022-01-01")
        ]["sentiment_score"].iloc[0],
        np.mean([0.71, -0.23]),
    )
