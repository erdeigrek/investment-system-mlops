import streamlit as st

st.set_page_config(
    page_title="System wspomagania decyzji inwestycyjnych",
    page_icon="📈",
    layout="wide",
)

st.title("System wspomagania decyzji inwestycyjnych")
st.subheader(
    "z wykorzystaniem metod sztucznej inteligencji i analizy języka naturalnego"
)

st.markdown("""
---
### Nawigacja

Wybierz widok z menu po lewej stronie:

- **📊 Dane giełdowe** — historyczne notowania OHLCV dla wybranej spółki
- **🗞️ Analiza sentymentu** — wyniki scoringu NLP artykułów finansowych
- **🤖 Rekomendacje ML** — aktualny ranking spółek generowany przez model
- **💼 Portfel** — interaktywny symulator backtestowy

---
### O systemie

System wykorzystuje regresję liniową wytrenowaną na cechach momentum,
zmienności i sentymentu NLP do generowania sygnałów rankingowych
dla 25 spółek notowanych na NYSE i NASDAQ.

Dane cenowe: Yahoo Finance (2018--2024)  
Dane newsowe: Marketaux API (FinBERT / GermanFinBERT)  
Walidacja: walk-forward cross-validation, 4 foldy OOS (2021--2024)
""")
