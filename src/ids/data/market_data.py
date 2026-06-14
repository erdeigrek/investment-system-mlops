import pandas as pd
import yfinance as yf
from datetime import date
from pathlib import Path


def fetch_yfinance_symbol(symbol: str, start: date, end: date) -> pd.DataFrame:
    raw = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"No data returned for {symbol}")

    df = raw.reset_index()
    df.columns = [
        c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns
    ]
    df["symbol"] = symbol.upper()
    df["market"] = "us"

    cols = ["date", "open", "high", "low", "close", "volume", "symbol", "market"]
    return df[cols].sort_values("date").reset_index(drop=True)


def fetch_yfinance_universe(cfg: dict) -> pd.DataFrame:
    start = date.fromisoformat(cfg["dates"]["start"])
    end = date.fromisoformat(cfg["dates"]["end"])

    frames = []
    for symbol in cfg["universe"]["us"]:
        print(f"  Pobieranie {symbol}...")
        frames.append(fetch_yfinance_symbol(symbol, start, end))

    df = pd.concat(frames, ignore_index=True)
    validate_prices(df)
    return df


def validate_prices(df: pd.DataFrame) -> None:
    required_columns = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "symbol",
        "market",
    ]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    if df[["date", "open", "close"]].isnull().any().any():
        raise ValueError("Price columns contain null values")

    if (df["high"] < df["low"]).any():
        raise ValueError("High price is less than low price for some records")

    if (
        (df["open"] <= 0).any()
        or (df["high"] <= 0).any()
        or (df["low"] <= 0).any()
        or (df["close"] <= 0).any()
    ):
        raise ValueError("Price columns contain negative values or equals zero")

    if (df["volume"] < 0).any():
        raise ValueError("Volume column contains negative values")

    if (df["high"] < df[["open", "close"]].max(axis=1) - 1e-6).any():
        raise ValueError("High is lower than open/close for some rows")

    if (df["low"] > df[["open", "close"]].min(axis=1) + 1e-6).any():
        raise ValueError("Low is higher than open/close for some rows")

    if df.duplicated(["date", "symbol", "market"]).any():
        raise ValueError("Duplicate (market, symbol, date) rows detected")


def save_prices(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_prices(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    validate_prices(df)
    return df
