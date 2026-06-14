# PROJECT_AUDIT.md — Week 1 Day 1

Project: End-to-End Investment Decision Support System  
Repo reviewed: `Investment_System-main`  
Audit date: 2026-06-12

## 1. Executive summary

The current repo is a solid research/BSc project, not yet an application-grade portfolio project.

What is already valuable:

- Existing ML/backtesting logic is present and mostly modular.
- There are real Parquet data artifacts and a trained `joblib` model artifact.
- The Streamlit dashboard already demonstrates the business/research flow.
- There are pytest tests for targets, strategies, sentiment aggregation, and dataset construction.
- README already explains the core research idea and public Streamlit demo.

Main problem:

- The project is not yet structured as a deployable system. Streamlit loads data/model directly, paths are hardcoded, scripts contain experiment logic and side effects, dependencies are split incorrectly, and there is no FastAPI/Docker boundary.

Recommended direction:

- Do not rewrite the ML logic.
- Extract stable business logic into clean modules.
- Add a thin FastAPI layer around inference and backtesting.
- Make Streamlit call API instead of importing model/backtest logic.
- Add Docker/test/README improvements in small commits.

## 2. Current repo structure

```text
Investment_System-MLOPS/
├── configs/
│   ├── base.yaml
│   └── folds.yaml
├── data/
│   ├── raw/prices.parquet
│   └── processed/sentiment_data.parquet
│   └── marketaux_monthly/
├── docs/
|   |__ PROJECT_AUDIT.md
├── results/
|   ├── backtests/
|   ├── grid_search/
│   └── best_model.joblib
├── scripts/
│   ├── compare_ml_baseline.py
│   ├── grid_search.py
│   ├── run_baseline_real.py
│   └── save_best_model.py
├── src/
│   ├── backtests/
│   │   └── portfolio_backtest.py
│   └── investment_system/
│       ├── common/
│       ├── features/
│       ├── ingestion/
│       ├── pipelines/
│       ├── strategies/
│       ├── targets/
│       └── tests/
├── streamlit_app/
│   ├── app.py
│   ├── pages/
│   └── utils/
├── README.md
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

## 3. Main logic inventory

| Area | Current files | Assessment | Target module |
|---|---|---:|---|
| Price data ingestion | `src/investment_system/ingestion/market_data.py`, `run_market_data.py` | Useful, but `yfinance` import breaks tests when dependency is absent. | `src/ids/data/market_data.py` |
| News ingestion | `download_sentiment_data.py` | Useful but too script-like. Keep for later pipeline work. | `src/ids/data/news_ingestion.py` or `scripts/` for now |
| NLP sentiment scoring | `features/nlp_sentiment.py`, `ingestion/sentiment_data.py` | Important but currently loads Transformers models at import time. Bad for API/test startup. | `src/ids/features/nlp_sentiment.py` with lazy model loading |
| Price features | `features/price_features.py` | Good candidate to keep almost as-is. Needs small cleanup. | `src/ids/features/price_features.py` |
| Sentiment features | `features/sentiment_features.py` | Small and useful. | `src/ids/features/sentiment_features.py` |
| Dataset build | `pipelines/make_dataset.py` | Core logic. Needs path/config cleanup. | `src/ids/data/dataset.py` or `src/ids/features/dataset.py` |
| Target generation | `targets/make_log_return_target.py` | Good testable module. | `src/ids/models/targets.py` |
| ML strategy | `strategies/ml_strategy.py` | Useful for backtest and inference ranking. | `src/ids/models/strategy.py` or `src/ids/backtesting/strategy.py` |
| Baseline strategy | `strategies/baseline.py` | Useful for evaluation, not MVP API first. | `src/ids/backtesting/baseline.py` |
| Portfolio backtest | `src/backtests/portfolio_backtest.py` | Valuable, but package should move under one namespace. | `src/ids/backtesting/engine.py` |
| Model training/evaluation | `scripts/compare_ml_baseline.py`, `grid_search.py`, `save_best_model.py` | Useful but too large/script-like. Keep outside API. | `scripts/experiments/` + later `src/ids/models/training.py` |
| Inference | Streamlit page 3/4 + `streamlit_app/utils/predictions.py` | Needs extraction urgently. | `src/ids/models/inference.py` |
| Dashboard | `streamlit_app/` | Works but directly imports model/data. | `src/ids/dashboard/` or keep `streamlit_app/`, but use API client |
| Config/paths | `common/config.py`, `common/paths.py`, YAML files | Good start, but paths create dirs at import. | `src/ids/config/settings.py` |
| Tests | `src/investment_system/tests/` | Good start but should move to root `tests/`; some tests are not CI-safe. | `tests/` |

## 4. What should stay, move, or be frozen

### Keep and refactor now

These should become the core app modules:

- `features/price_features.py`
- `features/sentiment_features.py`
- `pipelines/make_dataset.py`
- `targets/make_log_return_target.py`
- `strategies/ml_strategy.py`
- `backtests/portfolio_backtest.py`
- model loading/prediction code from Streamlit pages 3 and 4

### Keep as experiment/research scripts for now

Do not delete, but do not put them inside API paths yet:

- `scripts/compare_ml_baseline.py`
- `scripts/grid_search.py`
- `scripts/save_best_model.py`
- `scripts/run_baseline_real.py`

Recommended target:

```text
scripts/
  experiments/
    compare_ml_baseline.py
    grid_search.py
  train/
    save_best_model.py
  smoke_test.py
```

### Freeze until later weeks

Do not spend Day 1-3 on these unless needed by tests:

- full Marketaux backfill flow
- fresh Transformer sentiment scoring
- MLflow
- PostgreSQL
- scheduled data refresh
- Evidently/drift reports

### Rename/reword before public portfolio polish

Current UI/README uses terms like `rekomendacje`, `KUP`, `SPRZEDAJ`.
For a portfolio project this should become:

- `research signals`
- `model ranking`
- `simulated BUY/SELL signal`
- `educational backtest`
- `not investment advice`

## 5. Key technical problems found

### P0 — Blockers for FastAPI/Docker MVP

1. No FastAPI app exists.
2. Streamlit calls data/model/backtest logic directly instead of calling an API.
3. Inference logic is duplicated in Streamlit pages and `streamlit_app/utils/predictions.py`.
4. Model artifact path is hardcoded: `results/best_model.joblib`.
5. Dataset paths are hardcoded: `data/raw/prices.parquet`, `data/processed/sentiment_data.parquet`.
6. `pyproject.toml` has empty dependencies and says Python `>=3.11`, while target stack should be Python 3.12.
7. `requirements.txt` is missing important runtime dependencies used by code/README: `transformers`, `torch`; later it also needs `fastapi`, `uvicorn`, `pydantic`, `httpx`, `ruff`.
8. Tests are inside `src/investment_system/tests/`, not root `tests/`.
9. Some modules have import-time side effects:
   - `features/nlp_sentiment.py` downloads/loads HuggingFace models at import.
   - `common/paths.py` creates directories at import.
   - `streamlit_app/utils/predictions.py` loads the model at import.
   - `scripts/run_baseline_real.py` executes pipeline at import because it has no `if __name__ == "__main__"` guard.
10. Tests do not run in a clean environment from current package metadata. In this container, `pytest` collection failed because `yfinance` and `transformers` were unavailable.

### P1 — Quality issues to fix in Week 1/2

1. Mixed namespaces: `src/backtests` and `src/investment_system` should become one package namespace.
2. `sys.path.insert(...)` appears in Streamlit pages and scripts. This is a sign packaging is not clean.
3. `scripts/compare_ml_baseline.py` is over 1,100 lines and mixes config, training, baseline comparison, backtesting, Excel reporting, and console formatting.
4. `ExperimentConfig` and model metadata are not yet connected to the saved model artifact.
5. `best_model.joblib` contains only:
   - `model`
   - `feature_cols`
   - `trained_until`

   Missing for `/model/info`:
   - `model_version`
   - `model_type`
   - `feature_mode`
   - `target_mode`
   - `training_start`
   - `training_end`
   - validation/backtest metrics
   - artifact created timestamp
6. Several tests use random data without fixed seeds.
7. NLP tests call real model inference instead of mocks/fixtures.
8. `make_dataset.py` imports `market_data.py`, which imports `yfinance`. This means dataset tests require yfinance even when they do not fetch external data.
9. Streamlit dashboard has no API client layer.
10. Current README is good for BSc/demo, but not yet strong enough for ML/Data Engineering portfolio.

### P2 — Later cleanup

1. Add structured logging instead of `print` in reusable modules.
2. Add Pydantic config/settings later if needed, but do not overengineer Day 1.
3. Add model metadata JSON beside `best_model.joblib`.
4. Add `data/parquet/` or `artifacts/` convention.
5. Add MLflow in Week 6, not now.
6. Add PostgreSQL in Week 4, not now.

## 6. Proposed target structure

For this project, use one namespace. The plan mentions `src/ids`, so use that going forward.

```text
investment-decision-system/
├── src/
│   └── ids/
│       ├── __init__.py
│       ├── api/
│       │   ├── __init__.py
│       │   ├── main.py
│       │   ├── schemas.py
│       │   └── dependencies.py
│       ├── backtesting/
│       │   ├── __init__.py
│       │   ├── engine.py
│       │   ├── metrics.py
│       │   └── service.py
│       ├── config/
│       │   ├── __init__.py
│       │   └── settings.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── dataset.py
│       │   ├── market_data.py
│       │   └── validation.py
│       ├── features/
│       │   ├── __init__.py
│       │   ├── price_features.py
│       │   ├── sentiment_features.py
│       │   └── nlp_sentiment.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── inference.py
│       │   ├── registry.py
│       │   ├── strategy.py
│       │   └── targets.py
│       └── utils/
│           ├── __init__.py
│           └── logging.py
├── tests/
│   ├── unit/
│   └── api/
├── configs/
│   ├── config.yaml
│   └── folds.yaml
├── artifacts/
│   ├── model.joblib
│   └── model_metadata.json
├── data/
│   ├── raw/
│   ├── processed/
│   └── parquet/
├── streamlit_app/              # can stay here for Streamlit Cloud compatibility
│   ├── app.py
│   ├── pages/
│   └── api_client.py
├── scripts/
│   ├── smoke_test.py
│   ├── train/
│   └── experiments/
├── docs/
│   └── PROJECT_AUDIT.md
├── Dockerfile.api
├── Dockerfile.dashboard
├── docker-compose.yml
├── pyproject.toml
├── README.md
├── .env.example
└── .gitignore
```

## 7. Minimal FastAPI API design

Do this in Week 2, but prepare the module boundaries now.

### Endpoints

```text
GET  /health
GET  /model/info
POST /predict
POST /backtest
```

### `/predict` responsibility

Input:

```json
{
  "as_of_date": "2025-05-30",
  "top_k": 5
}
```

Output:

```json
{
  "as_of_date": "2025-05-30",
  "model_version": "0.1.0",
  "signals": [
    {"symbol": "AAPL", "score": 0.0123, "rank": 1, "signal": "buy_candidate"}
  ],
  "disclaimer": "Educational research output, not investment advice."
}
```

### `/backtest` responsibility

Input:

```json
{
  "start_date": "2024-01-01",
  "end_date": "2025-05-30",
  "top_k": 5,
  "fee_bps": 0,
  "initial_capital": 1000
}
```

Output:

```json
{
  "metrics": {
    "net_sharpe": 0.851,
    "max_net_drawdown_abs": 0.123,
    "final_net_equity": 2.33,
    "trade_rate": 0.05
  },
  "equity_curve": [
    {"date": "2024-01-02", "net_equity": 1.0}
  ],
  "disclaimer": "Educational backtest, not investment advice."
}
```

## 8. Refactor sequence for Week 1

### Day 1 — audit

Deliverable:

- `docs/PROJECT_AUDIT.md`
- module extraction list

Commit:

```text
docs: add initial project audit
```

### Day 2 — structure repo

Actions:

1. Create `src/ids/` package.
2. Add empty `__init__.py` files.
3. Move tests to root `tests/` later or now if easy.
4. Add `docs/` and place this audit there.
5. Update `pyproject.toml` package name and Python version.

Commit:

```text
chore: initialize project structure
```

### Day 3 — config cleanup

Actions:

1. Create `configs/config.yaml`.
2. Add `src/ids/config/settings.py`.
3. Move paths from hardcoded `ROOT / ...` into settings.
4. Do not use Pydantic Settings yet unless it helps immediately.

Commit:

```text
feat: add project configuration loader
```

### Day 4 — extract inference

Actions:

1. Create `src/ids/models/registry.py`:
   - load model artifact
   - validate required keys
   - expose model metadata
2. Create `src/ids/models/inference.py`:
   - load latest features/data
   - score rows
   - return ranked signals
3. Remove duplicate prediction logic from Streamlit later.

Commit:

```text
refactor: extract inference logic from dashboard
```

### Day 5 — extract backtesting service

Actions:

1. Move `portfolio_backtest.py` to `src/ids/backtesting/engine.py`.
2. Move/keep `run_ml_strategy` as model/backtest strategy.
3. Create service function:

```python
def run_model_backtest(start_date, end_date, top_k, fee_bps, initial_capital):
    ...
```

Commit:

```text
refactor: extract backtesting service
```

### Day 6 — smoke test

Actions:

1. Add `scripts/smoke_test.py`.
2. It should load model, generate ranking, run small backtest, print metrics.
3. It must not download data or load Transformer models.

Command:

```bash
python scripts/smoke_test.py
```

Commit:

```text
test: add smoke test for core pipeline
```

### Day 7 — review

Actions:

1. Update README with local setup.
2. Check that smoke test works.
3. Write `docs/week_1_review.md`.

## 9. Concrete file moves

Recommended mapping:

```text
src/investment_system/features/price_features.py
-> src/ids/features/price_features.py

src/investment_system/features/sentiment_features.py
-> src/ids/features/sentiment_features.py

src/investment_system/features/nlp_sentiment.py
-> src/ids/features/nlp_sentiment.py

src/investment_system/pipelines/make_dataset.py
-> src/ids/data/dataset.py

src/investment_system/targets/make_log_return_target.py
-> src/ids/models/targets.py

src/investment_system/strategies/ml_strategy.py
-> src/ids/models/strategy.py

src/investment_system/strategies/baseline.py
-> src/ids/backtesting/baseline.py

src/backtests/portfolio_backtest.py
-> src/ids/backtesting/engine.py

src/investment_system/common/config.py
-> src/ids/config/settings.py

src/investment_system/ingestion/market_data.py
-> src/ids/data/market_data.py

streamlit_app/utils/predictions.py
-> delete after replacing with src/ids/models/inference.py
```

## 10. What not to add yet

Do not add these in Week 1:

- PostgreSQL
- Alembic
- MLflow
- GitHub Actions cron
- Prefect
- Evidently
- S3
- auth
- Kubernetes
- Terraform
- Prometheus/Grafana

Reason: the MVP currently needs clean Python modules and a working API boundary first.

## 11. README updates needed after Day 1

Add a short section:

```markdown
## Project status

This project is being refactored from a research/BSc Streamlit application into an end-to-end ML/Data Engineering portfolio project.

Current focus:

- modular Python package
- FastAPI inference/backtesting API
- Dockerized local setup
- tests and CI

Disclaimer: this is an educational investment research/backtesting project, not investment advice.
```

## 12. Recommended next commit

```text
docs: add initial project audit
```

## 13. Biggest interview value after refactor

After this refactor, the strongest story will be:

> I started with a research ML/Streamlit project and refactored it into a deployable decision-support platform. I separated data processing, feature engineering, inference, backtesting, API, and dashboard layers. Then I containerized the system, added tests/CI, and later added prediction logging and experiment tracking.

That is much stronger than only saying: "I built a Streamlit app with a model." 

## Refactor progress

Completed:
- created the new `src/ids/` package namespace
- moved core modules into `ids.data`, `ids.features`, `ids.models`, `ids.backtesting`, and `ids.config`
- fixed package discovery in `pyproject.toml`
- added `scripts/smoke_imports.py`
- verified core imports with smoke test
- verified current test suite: 17 passed, 3 warnings

Verification commands:

```powershell
python scripts\smoke_imports.py
pytest