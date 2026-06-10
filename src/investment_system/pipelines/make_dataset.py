import pandas as pd
from pathlib import Path
import investment_system.ingestion.market_data as dt
import investment_system.features.price_features as pf
from investment_system.features.sentiment_features import add_sentiment_score_mean


def make_dataset_from_parquet(
    prices_data: Path,
    rolling_windows: tuple[int, ...],
    sentiment_data: Path | None = None,
    symbol_column: str = "symbol",
    date_column: str = "date",
    close_column: str = "close",
) -> pd.DataFrame:
    df = dt.load_prices(prices_data)
    df = make_dataset(
        df,
        rolling_windows,
        sentiment_data,
    )
    return df


def merge_sentiment_and_price(
    df_price: pd.DataFrame, df_sentiment: pd.DataFrame
) -> pd.DataFrame:
    return df_price.merge(df_sentiment, on=("symbol", "date"), how="left").fillna(0)


def make_dataset(
    data: pd.DataFrame,
    rolling_windows: tuple[int, ...],
    sentiment_path: Path | None = None,
) -> pd.DataFrame:
    df = data.copy()
    df = pf.add_price_features(df, rolling_windows)
    if sentiment_path:
        df_sentiment = pd.read_parquet(sentiment_path)
        df = merge_sentiment_and_price(df, df_sentiment)
        df = add_sentiment_score_mean(df, rolling_windows)
    return df


def save_dataset(df: pd.DataFrame, path: Path, horizon: int) -> None:
    full_path = path / f"dataset_h{horizon}.parquet"
    path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(full_path, index=False)
