# System wspomagania decyzji inwestycyjnych

System generowania rekomendacji inwestycyjnych oparty na metodach uczenia maszynowego i wielojęzycznej analizie sentymentu wiadomości finansowych.

Projekt realizowany w ramach pracy inżynierskiej.

**Demo:** [system-wspomagania-decyzji-inwestycyjnych.streamlit.app](https://system-wspomagania-decyzji-inwestycyjnych.streamlit.app)

---

## Opis systemu

System łączy dwie równoległe gałęzie przetwarzania danych:

- **Dane cenowe** — historyczne notowania OHLCV (Yahoo Finance, 2018–2024) przekształcane w cechy momentum i zmienności
- **Dane newsowe** — artykuły finansowe (Marketaux API) oceniane przez modele NLP: FinBERT (EN) i GermanFinBERT (DE)

Na ich podstawie model regresji liniowej rankinguje 25 spółek (NYSE/NASDAQ) i generuje sygnały BUY/SELL co 20 sesji giełdowych.

---

## Stack technologiczny

| Warstwa | Technologie |
|---|---|
| Dane | `yfinance`, `MarketAux API`, `pandas`, `parquet` |
| NLP | `transformers` (FinBERT, GermanFinBERT), `torch` |
| Machine Learning | `scikit-learn`, `TimeSeriesSplit` |
| Dashboard | `Streamlit`, `plotly` |
| Jakość kodu | `pytest`, `black`, `flake8` |

---

## Struktura projektu

```
Investment_System/
├── configs/            # Konfiguracja: spółki, daty, foldy CV
├── data/
│   ├── raw/            # Dane cenowe (prices.parquet)
│   └── processed/      # Zagregowany dzienny sentyment
├── results/            # Wytrenowany model (best_model.joblib)
├── scripts/            # Grid search, trening, backtest
├── src/
│   ├── backtests/      # Silnik backtestowy (equity, Sharpe, drawdown)
│   └── investment_system/
│       ├── features/   # Cechy cenowe i NLP
│       ├── ingestion/  # Pobieranie danych
│       ├── pipelines/  # Budowa datasetu
│       ├── strategies/ # Strategia ML i baseline
│       └── targets/    # Definicja targetu
└── streamlit_app/      # Dashboard (4 strony)
```

---

## Uruchomienie lokalne

```bash
git clone https://github.com/erdeigrek/Investment_System.git
cd Investment_System
pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

---

## Testy

```bash
pytest src/investment_system/tests/ -v
```

---

## Dashboard

| Strona | Opis |
|---|---|
| Dane giełdowe | Historyczne notowania OHLCV + SMA20/SMA50 + wolumen |
| Analiza sentymentu | Rolling sentiment NLP vs cena spółki |
| Rekomendacje ML | Ranking BUY/SELL z wyborem dnia rebalansowania |
| Portfel | Interaktywny symulator backtestowy (Sharpe, equity curve, drawdown) |

---

## Walidacja modelu

- Walk-forward cross-validation (4 foldy OOS: 2021–2024)
- Testy ablacyjne: z/bez sentymentu NLP
- Grid search po trybach cech i targetu
- Benchmark: strategia momentum (baseline)



## Current refactor status

This repository is being refactored from a research/BSc project into a modular ML/Data Engineering portfolio project.

Current package namespace:
