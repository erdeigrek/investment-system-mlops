import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from TICKERS import TICKERS


@st.cache_data
def load_data():
    return pd.read_parquet(
        Path(__file__).resolve().parents[2] / "data" / "raw" / "prices.parquet"
    )


st.title("Dane Giełdowe")
ticker = st.selectbox("Wybierz spółkę", options=TICKERS)
st.subheader(f"Kurs {ticker}")

df = load_data()
df = df[df["symbol"] == ticker].copy()
df["SMA20"] = df["close"].rolling(20).mean()
df["SMA50"] = df["close"].rolling(50).mean()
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

# 1 WYKRES - CLOSE, SMA20,SMA50
fig = go.Figure()
fig.add_trace(go.Scatter(x=df["date"], y=df["close"], name="Close"))
fig.add_trace(go.Scatter(x=df["date"], y=df["SMA20"], name="SMA20"))
fig.add_trace(go.Scatter(x=df["date"], y=df["SMA50"], name="SMA50"))

fig.update_layout(xaxis_title="Date", yaxis_title="Price ($)")
st.plotly_chart(fig, use_container_width=True)

# 2 WYKRES

fig2 = make_subplots(
    rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05
)

fig2.add_trace(go.Scatter(x=df["date"], y=df["close"], name="Close"), row=1, col=1)
fig2.add_trace(go.Bar(x=df["date"], y=df["volume"], name="Volume"), row=2, col=1)

fig2.update_layout(yaxis_title="Price ($)", yaxis2_title="Volume")

st.plotly_chart(fig2, use_container_width=True)

col1, col2, col3, col4 = st.columns(4)

days = st.slider("Liczba dni:", min_value=1, max_value=60, value=30)

with col1:
    st.metric(label="Cena ", value="$ " + str(np.round(df["close"].iloc[-1], 3)))

with col2:
    st.metric(
        label=f"Zmiana ceny z {days} dni. ",
        value="$ " + (str(np.round(df["close"].iloc[-days - 1], 3))),
        delta=np.round(df["close"].iloc[-1] - df["close"].iloc[-days - 1], 3),
    )

with col3:
    st.metric(
        label=f"📈 Najwyższa cena z {days} dni. ",
        value="$ " + (str(np.round((df["close"].tail(days + 1).max()), 3))),
    )
with col4:
    st.metric(
        label=f"📉 Najniższa cena z {days} dni. ",
        value="$ " + (str(np.round((df["close"].tail(days + 1).min()), 3))),
    )
