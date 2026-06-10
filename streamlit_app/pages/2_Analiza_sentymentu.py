import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TICKERS import TICKERS


@st.cache_data
def load_data(file_name: str):
    return pd.read_parquet(Path(__file__).resolve().parents[2] / "data" / file_name)


st.title("Analiza sentymentu")
ticker = st.selectbox("Wybierz spółkę", options=TICKERS)
st.subheader(f"Artykuły o {ticker}")


df = load_data("processed/sentiment_data.parquet")
df = df[df["symbol"] == ticker].copy()


df_prices = load_data("raw/prices.parquet")
df_prices = df_prices[df_prices["symbol"] == ticker].copy()


date_range = st.date_input(
    "Zakres dat",
    value=(df["date"].min(), df["date"].max()),
    min_value=df["date"].min(),
    max_value=df["date"].max(),
)

if len(date_range) == 2:
    df = df[
        (df["date"] >= pd.Timestamp(date_range[0]))
        & (df["date"] <= pd.Timestamp(date_range[1]))
    ]
    df_prices = df_prices[
        (df_prices["date"] >= pd.Timestamp(date_range[0]))
        & (df_prices["date"] <= pd.Timestamp(date_range[1]))
    ]
fig = go.Figure()

df["sentiment_score_SMA20"] = df["sentiment_score"].rolling(20).mean()
df["sentiment_score_SMA50"] = df["sentiment_score"].rolling(50).mean()
fig.add_trace(
    go.Scatter(
        x=df["date"],
        y=df["sentiment_score_SMA20"],
        name="Wynik sentymentu SMA20",
        line=dict(color="rgb(100,150,255)"),
    )
)
fig.add_trace(
    go.Scatter(
        x=df["date"],
        y=df["sentiment_score_SMA50"],
        name="Wynik sentymentu SMA50",
        line=dict(color="rgb(255,100,50)"),
    )
)
fig.update_layout(xaxis_title="Data", yaxis_title="Wynik sentymentu ")
st.plotly_chart(fig, use_container_width=True)


fig2 = make_subplots(
    rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05
)

fig2.add_trace(
    go.Scatter(x=df_prices["date"], y=df_prices["close"], name="Close"), row=1, col=1
)
fig2.add_trace(
    go.Scatter(
        x=df["date"], y=df["sentiment_score_SMA20"], name="sentiment score SMA20"
    ),
    row=2,
    col=1,
)

fig2.update_layout(yaxis_title="Price ($)", yaxis2_title="Sentyment")

st.plotly_chart(fig2, use_container_width=True)
