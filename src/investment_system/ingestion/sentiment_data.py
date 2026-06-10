import pandas as pd
from pathlib import Path
from investment_system.features.nlp_sentiment import add_nlp_sentiment_score, _models


def load_news(path: Path) -> pd.DataFrame:

    df = pd.read_parquet(path)
    return df


def load_symbol_news(data_root: Path, symbol: str) -> pd.DataFrame:
    path = Path(data_root) / symbol
    data = Path(path).glob("*.parquet")
    df = pd.DataFrame()
    for month in data:
        one_month = load_news(month)
        df = pd.concat([df, one_month], ignore_index=True)
    return df


def load_all_symbols_news(data_root: Path) -> pd.DataFrame:
    paths = Path(data_root).iterdir()
    symbols = [path.name for path in paths if path.is_dir()]
    df = pd.DataFrame()
    for symbol in symbols:
        df = pd.concat([df, load_symbol_news(data_root, symbol)], ignore_index=True)
    return df


def get_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    df = df.groupby(["symbol", "date"])["sentiment_score"].agg("mean").reset_index()
    df["date"] = pd.to_datetime(df["date"])
    return df


def build_sentiment_pipeline(data_root: Path) -> pd.DataFrame:
    df = load_all_symbols_news(data_root)
    scored_parts = []
    for lang, group in df.groupby("language"):
        if lang not in _models:
            continue
        scored_parts.append(add_nlp_sentiment_score(group, lang))

    df = pd.concat(scored_parts)
    df = extract_sentiment(df)
    df = get_daily_sentiment(df)
    return df


def extract_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    extracted = df[["requested_symbol", "published_at", "sentiment_score"]].copy()
    extracted["published_at"] = pd.to_datetime(extracted["published_at"]).dt.date
    return extracted.rename(
        columns={"published_at": "date", "requested_symbol": "symbol"}
    )


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[3]
    BASE = ROOT / "data" / "marketaux_monthly"
    en_root = BASE
    de_root = BASE / "de"
    df_en = build_sentiment_pipeline(en_root)
    df_de = build_sentiment_pipeline(de_root)
    df = pd.concat([df_en, df_de])
    df = get_daily_sentiment(df)
    df.to_parquet(ROOT / "data" / "processed" / "sentiment_data.parquet")
