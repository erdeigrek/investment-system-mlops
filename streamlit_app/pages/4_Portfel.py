import sys
import streamlit as st
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from investment_system.pipelines.make_dataset import make_dataset_from_parquet
import joblib
from investment_system.strategies.ml_strategy import run_ml_strategy
from backtests.portfolio_backtest import run_portfolio_backtest
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parents[1] / "results"


@st.cache_data
def load_data(prices_file_name: str, sentiment_file_name: str) -> pd.DataFrame:
    return make_dataset_from_parquet(
        ROOT / "data" / "raw" / prices_file_name,
        (20, 60, 120, 180, 252),
        ROOT / "data" / "processed" / sentiment_file_name,
    )


@st.cache_resource
def load_model() -> dict:
    return joblib.load(ROOT / "results" / "best_model.joblib")


@st.cache_data
def add_score(df: pd.DataFrame) -> pd.DataFrame:
    artifact = load_model()
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    mask = df[feature_cols].notna().all(axis=1)
    df = df.copy()
    df.loc[mask, "score"] = model.predict(df.loc[mask, feature_cols])
    return df


def create_results(
    df: pd.DataFrame, top_k: int, fee_bps: int
) -> tuple[pd.DataFrame, dict]:
    df = df[df["date"].dt.year.isin([2024, 2025])].copy()
    df = run_ml_strategy(df, 20, top_k)
    _, portfolio, metrics = run_portfolio_backtest(df, fee_bps=fee_bps)
    return portfolio, metrics


INITIAL_CAPITAL = 1_000

st.title("Portfel")

df = load_data(
    prices_file_name="prices.parquet",
    sentiment_file_name="sentiment_data.parquet",
)
df = add_score(df)

fee = st.slider(
    "Prowizja transakcyjna (bps)",
    min_value=0,
    max_value=10,
    value=0,
    help="1 bps = 0.01% wartości transakcji",
)
top_k = st.slider(
    "Liczba spółek w portfelu",
    min_value=1,
    max_value=10,
    value=5,
    help="Top N spółek wg sygnału ML",
)

portfolio, metrics = create_results(df, top_k=top_k, fee_bps=fee)

final_value = metrics["final_net_equity"] * INITIAL_CAPITAL
max_dd_pct = metrics["max_net_drawdown_abs"] * 100

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        label="Netto Sharpe",
        value=f"{metrics['net_sharpe']:.3f}",
        help="Roczny wskaźnik Sharpe'a po kosztach. Wartości > 1 są uznawane za dobre.",
    )
with col2:
    st.metric(
        label="Końcowa wartość portfela",
        value=f"$ {final_value:,.2f}",
        delta=f"{final_value - INITIAL_CAPITAL:,.2f}",
    )
with col3:
    st.metric(
        label="Maks. obsunięcie",
        value=f"{max_dd_pct:.1f}%",
        help="Maksymalna strata od szczytu",
    )
with col4:
    st.metric(
        label="Częstotliwość rebalansowania",
        value=f"{metrics['trade_rate']:.1%}",
        help="Odsetek dni, w których portfel był rebalansowany",
    )

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=portfolio["date"],
        y=portfolio["net_equity"],
        name="Wartość portfela",
        line=dict(color="#378ADD"),
    )
)
fig.update_layout(
    xaxis_title="Data",
    yaxis_title="Wartość portfela",
    margin=dict(l=0, r=0, t=24, b=0),
)
st.plotly_chart(fig, use_container_width=True)
