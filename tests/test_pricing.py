"""HDD vector, period index, payoffs and burn price."""

import numpy as np
import pandas as pd
import pytest

from weather_derivatives.pricing import burn_price, call_payoff, hdd, period_index, put_payoff


def test_hdd_counts_days_below_threshold():
    T = pd.Series([-1.0, 4.99, 5.0, 12.0, np.nan], index=pd.date_range("2024-01-01", periods=5))
    out = hdd(T)
    assert out.iloc[:4].tolist() == [1.0, 1.0, 0.0, 0.0]  # 5.0 is not below 5
    assert np.isnan(out.iloc[4])


def test_period_index_q1_sum():
    idx = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    s = pd.Series(1.0, index=idx)
    q1 = period_index(s)
    assert q1.to_dict() == {2023: 90.0, 2024: 91.0}  # 2024 is a leap year


def test_payoffs_and_per_year_strikes():
    I = pd.Series([40.0, 25.0], index=[2015, 2016])
    assert call_payoff(I, 30.0, 1000).tolist() == [10000.0, 0.0]
    assert put_payoff(I, 30.0, 1000).tolist() == [0.0, 5000.0]
    K = pd.Series([42.0, 20.0], index=[2015, 2016])
    assert call_payoff(I, K, 1000).tolist() == [0.0, 5000.0]


def test_burn_price_uses_sample_std():
    p = burn_price([0.0, 1000.0, 2000.0], k=0.2)
    assert p.mean == 1000.0
    assert p.std == pytest.approx(1000.0)  # n - 1 in the denominator
    assert p.price == pytest.approx(1200.0)
