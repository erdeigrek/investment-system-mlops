import pandas as pd


def add_sentiment_score_mean(
    df: pd.DataFrame, windows: tuple[int, ...]
) -> pd.DataFrame:

    df = df.sort_values(["symbol", "date"])
    df["sentiment_score"] = df.groupby("symbol")["sentiment_score"].shift(1).fillna(0)
    for window in windows:
        df[f"sentiment_score_mean_{window}"] = (
            df.groupby("symbol")["sentiment_score"]
            .rolling(window=window)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return df
