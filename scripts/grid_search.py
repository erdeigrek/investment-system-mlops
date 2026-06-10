from __future__ import annotations

import sys
import itertools
from pathlib import Path
from datetime import datetime
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

sys.path.insert(0, str(ROOT / "scripts"))
from compare_ml_baseline import ExperimentConfig, main

FEATURE_MODES = [
    "momentum_only",
    "momentum_plus_high",
    "all",
]
TARGET_MODES = ["absolute", "excess"]
SENTIMENT_OPTIONS = [False, True]

HORIZON = 20
TOP_K = 5
ROLLING_WINDOWS = (20, 60, 120, 180, 252)


def run_grid() -> None:
    combinations = list(
        itertools.product(FEATURE_MODES, TARGET_MODES, SENTIMENT_OPTIONS)
    )
    print(f"Liczba kombinacji: {len(combinations)}")

    all_summary_rows: list[dict[str, Any]] = []

    for idx, (feature_mode, target_mode, use_sentiment) in enumerate(
        combinations, start=1
    ):
        tag = f"{feature_mode}__{target_mode}__nlp={use_sentiment}"
        print(f"\n[{idx}/{len(combinations)}] {tag}")

        cfg = ExperimentConfig(
            horizon=HORIZON,
            top_k=TOP_K,
            target_mode=target_mode,
            feature_set_mode=feature_mode,
            rolling_windows=ROLLING_WINDOWS,
            use_sentiment=use_sentiment,
        )

        try:
            all_metrics = main(cfg)
            for row in all_metrics:
                all_summary_rows.append(
                    {
                        "experiment": tag,
                        "feature_mode": feature_mode,
                        "target_mode": target_mode,
                        "use_sentiment": use_sentiment,
                        **row,
                    }
                )
        except Exception as e:
            print(f"  BLAD: {e}")
            all_summary_rows.append(
                {
                    "experiment": tag,
                    "feature_mode": feature_mode,
                    "target_mode": target_mode,
                    "use_sentiment": use_sentiment,
                    "error": str(e),
                }
            )

    df = pd.DataFrame(all_summary_rows)
    out_dir = ROOT / "results" / "grid_search"
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"grid_search_{timestamp}.xlsx"

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="all_results", index=False)

        summary = (
            df.groupby(["experiment", "model"])
            .agg(
                chained_equity=("final_net_equity", "prod"),
                avg_sharpe=("net_sharpe", "mean"),
                avg_ic=("IC_score_mean", "mean"),
                avg_ic_pos=("Positive_IC_score_ratio", "mean"),
            )
            .reset_index()
            .sort_values("chained_equity", ascending=False)
        )
        summary.to_excel(writer, sheet_name="summary", index=False)

    print(f"\nZapisano grid search do: {out_path}")


if __name__ == "__main__":
    run_grid()
