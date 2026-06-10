import numpy as np
import pandas as pd
from investment_system.strategies.ml_strategy import (
    rebalance_day,
    add_weight_hold,
    add_signal_hold,
    signal_decision,
)

PERIODS = 6
dates = pd.date_range(start="2022-01-01", periods=PERIODS)
df = pd.DataFrame(
    {
        "symbol": ["AAPL"] * PERIODS,
        "date": list(dates),
        "open": np.concatenate(
            [
                np.round(
                    np.linspace(150, 300, PERIODS) + np.random.normal(0, 1, PERIODS), 2
                ),
            ]
        ),
        "close": np.concatenate(
            [
                np.round(
                    np.linspace(151, 371, PERIODS) + np.random.normal(0, 1, PERIODS), 2
                ),
            ]
        ),
    }
)


def test_rebalance_day():
    df2 = rebalance_day(df, 3)
    assert df2["rebalance_day"].iloc[[0, 3]].all()
    assert not df2["rebalance_day"].iloc[[1, 2, 4, 5]].any()


df2 = pd.DataFrame(
    {
        "symbol": ["AAPL"] * 3 + ["NVDA"] * 3,
        "open": [115, 123, 89, 67, 54, 143],
        "close": [118, 122, 144, 75, 46, 100],
        "date": ["2022-01-01", "2022-01-02", "2022-01-03"] * 2,
        "rebalance_day": [True, False, True, True, False, True],
        "rank": [1, 2, 1, 3, 1, 2],
        "score": [0.8, 0.5, 0.3, 0.9, -0.1, 0.6],
    }
)


def test_signal_decision():
    df_signal = signal_decision(df2, 2)
    pd.testing.assert_series_equal(
        df_signal["signal_decision"],
        pd.Series([1, np.nan, 1, 0, np.nan, 1]),
        check_names=False,
        obj="Signal_decision values are incorrect",
    )


def test_weight_hold():
    df3 = signal_decision(df2, 2)
    df3 = add_signal_hold(df3)
    df3 = add_weight_hold(df3, 2)
    n_active = df3.groupby("date")["signal_hold"].transform("sum")
    weight_sum = df3.groupby("date")["weight_hold"].transform("sum")
    mask = n_active > 0

    assert np.isclose(weight_sum[mask], 1.0, atol=1e-6).all()
    assert np.isclose(weight_sum[~mask], 0.0, atol=1e-6).all()
