import sys
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from investment_system.pipelines.make_dataset import make_dataset_from_parquet
from investment_system.strategies.ml_strategy import rebalance_day

ROOT = Path(__file__).resolve().parents[2]
HOLDING_PERIOD = 20


@st.cache_data
def load_data() -> pd.DataFrame:
    return make_dataset_from_parquet(
        ROOT / "data" / "raw" / "prices.parquet",
        (20, 60, 120, 180, 252),
        ROOT / "data" / "processed" / "sentiment_data.parquet",
    )


@st.cache_resource
def load_model() -> dict:
    return joblib.load(ROOT / "results" / "best_model.joblib")


@st.cache_data
def build_scored_df(df: pd.DataFrame) -> pd.DataFrame:
    artifact = load_model()
    feature_cols = artifact["feature_cols"]
    df = df.copy()
    mask = df[feature_cols].notna().all(axis=1)
    df.loc[mask, "score"] = artifact["model"].predict(df.loc[mask, feature_cols])
    df = df[df["date"].dt.year.isin([2024, 2025])].copy()
    df = rebalance_day(df, HOLDING_PERIOD)
    return df


def get_rebalance_dates(df: pd.DataFrame) -> list:
    dates = (
        df[df["rebalance_day"] & df["score"].notna()]["date"]
        .drop_duplicates()
        .sort_values(ascending=False)
    )
    return dates.dt.date.tolist()


def get_ranking(df: pd.DataFrame, date: object, top_k: int) -> pd.DataFrame:
    day = df[df["date"].dt.date == date].copy()
    day["rank"] = day["score"].rank(ascending=False)
    day = day.sort_values("rank")
    day["Rekomendacja"] = np.where(day["rank"] <= top_k, "🟢 KUP", "🔴 SPRZEDAJ")
    return day[["rank", "symbol", "score", "Rekomendacja"]].rename(
        columns={"rank": "Pozycja"}
    )


# ── UI ──────────────────────────────────────────────────────────────────────

st.title("Rekomendacje ML")

with st.spinner("Ładowanie danych i modelu..."):
    df = load_data()
    df = build_scored_df(df)

rebalance_dates = get_rebalance_dates(df)

col1, col2 = st.columns([2, 1])
with col1:
    selected_date = st.selectbox(
        "Dzień rebalansowania",
        options=rebalance_dates,
        format_func=lambda d: d.strftime("%Y-%m-%d"),
        help=f"Co {HOLDING_PERIOD} sesji model wyznacza nowy skład portfela.",
    )
with col2:
    top_k = st.slider("Liczba spółek BUY", min_value=1, max_value=10, value=5)

if selected_date:
    ranking = get_ranking(df, selected_date, top_k)
    st.subheader(f"Ranking na {selected_date}")
    st.dataframe(ranking, hide_index=True, use_container_width=True)
