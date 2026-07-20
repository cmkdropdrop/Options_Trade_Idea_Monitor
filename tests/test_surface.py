import numpy as np
import pandas as pd
import pytest

from energy_rv.surface import fit_robust_smile, interpolate_constant_maturity


def test_robust_smile_resists_single_outlier() -> None:
    x = np.linspace(-0.3, 0.3, 17)
    truth = 0.35 - 0.10 * x + 0.25 * x**2
    observed = truth.copy()
    observed[3] += 0.8
    fit = fit_robust_smile(x, observed, np.ones_like(x))
    assert fit.volatility(0.0) == pytest.approx(0.35, abs=0.02)
    assert fit.linear == pytest.approx(-0.10, abs=0.08)


def test_constant_maturity_interpolates_total_variance() -> None:
    frame = pd.DataFrame(
        {
            "analysis_date": [pd.Timestamp("2025-01-01")] * 2,
            "asset": ["LO", "LO"],
            "dte": [20.0, 40.0],
            "atm_iv": [0.20, 0.40],
            "put25_iv": [0.25, 0.45],
            "call25_iv": [0.18, 0.38],
            "quality_score": [0.8, 0.9],
        }
    )
    result = interpolate_constant_maturity(frame, [30])
    expected_variance = np.interp(30, [20, 40], [0.2**2 * 20 / 365, 0.4**2 * 40 / 365])
    expected_iv = np.sqrt(expected_variance * 365 / 30)
    assert result.iloc[0]["atm_iv"] == pytest.approx(expected_iv)
    assert result.iloc[0]["quality_score"] == 0.8


def test_near_extrapolation_is_flagged_and_quality_penalized() -> None:
    frame = pd.DataFrame(
        {
            "analysis_date": [pd.Timestamp("2025-01-01")] * 2,
            "asset": ["LO", "LO"],
            "dte": [35.0, 65.0],
            "atm_iv": [0.3, 0.32],
            "put25_iv": [0.34, 0.35],
            "call25_iv": [0.29, 0.31],
            "quality_score": [0.8, 0.9],
        }
    )
    result = interpolate_constant_maturity(frame, [30], max_extrapolation_days=7)
    assert result.iloc[0]["interpolation_mode"] == "near_extrapolation"
    assert result.iloc[0]["quality_score"] == pytest.approx(0.6)
