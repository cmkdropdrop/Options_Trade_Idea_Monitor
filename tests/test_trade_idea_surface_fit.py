from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from energy_rv.trade_idea_surface_fit import (
    FIT_METHOD_VERSION,
    SurfaceFitDiagnosticError,
    build_current_surface_fit_diagnostics,
)


def _listed_smile_rows(
    *,
    analysis_date: str,
    asset: str,
    expiration: str,
    dte: float,
    futures_price: float,
    intercept: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    log_moneyness = (-0.30, -0.22, -0.14, -0.07, -0.01, 0.01, 0.07, 0.14, 0.22, 0.30)
    for index, x_value in enumerate(log_moneyness):
        option_kind = "P" if x_value < 0.0 else "C"
        strike = futures_price * math.exp(x_value)
        # The alternating perturbation cannot be absorbed entirely by a quadratic. It
        # therefore supplies a known non-zero calibration error for the unit-scaling test.
        perturbation = -0.004 if index % 2 == 0 else 0.006
        implied_vol = intercept - 0.08 * x_value + 0.25 * x_value**2 + perturbation
        if option_kind == "P":
            mid = 0.20 + 0.80 * strike / futures_price
        else:
            mid = 1.35 - 0.80 * strike / futures_price
        rows.append(
            {
                "analysis_date": analysis_date,
                "asset": asset,
                "expiration": pd.Timestamp(expiration, tz="UTC"),
                "instrument_class": option_kind,
                "strike_price": strike,
                "futures_price": futures_price,
                "dte": dte,
                "mid": mid,
                "implied_vol": implied_vol,
                "bid_iv": implied_vol - 0.02,
                "ask_iv": implied_vol + 0.02,
                "iv_spread": 0.04,
                "log_moneyness": x_value,
                "relative_spread": 0.08 + 0.002 * index,
                "quote_coverage": 0.90 + 0.005 * index,
                "bid_size": 10.0 + index,
                "ask_size": 12.0 + index,
            }
        )
    return rows


def _snapshot_panel() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    specifications = (
        ("ON", "2026-08-28", 45.0, 3.25, 0.42),
        ("LO", "2026-09-14", 60.0, 75.0, 0.32),
        ("ON", "2026-10-12", 90.0, 3.30, 0.44),
        ("LO", "2026-08-14", 30.0, 76.0, 0.30),
    )
    for asset, expiration, dte, futures_price, intercept in specifications:
        rows.extend(
            _listed_smile_rows(
                analysis_date="2026-07-14",
                asset=asset,
                expiration=expiration,
                dte=dte,
                futures_price=futures_price,
                intercept=intercept,
            )
        )

    # A complete but intentionally very different later surface proves that as_of is
    # an exact point-in-time key rather than a request to take the latest available day.
    later = _listed_smile_rows(
        analysis_date="2026-07-15",
        asset="LO",
        expiration="2026-08-15",
        dte=31.0,
        futures_price=76.0,
        intercept=0.80,
    )
    rows.extend(later)
    return pd.DataFrame(rows).sample(frac=1.0, random_state=17).reset_index(drop=True)


def _assert_finite_numbers(value: object) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _assert_finite_numbers(item)
    elif isinstance(value, list):
        for item in value:
            _assert_finite_numbers(item)
    elif isinstance(value, (float, np.floating)):
        assert math.isfinite(float(value))


def test_current_surface_fit_is_point_in_time_sorted_and_in_vol_points() -> None:
    panel = _snapshot_panel()
    diagnostics = build_current_surface_fit_diagnostics(
        panel,
        as_of="2026-07-14",
        bins=6,
        curve_points=17,
    )

    assert diagnostics["as_of"] == "2026-07-14"
    assert diagnostics["method_version"] == FIT_METHOD_VERSION
    assert diagnostics["data_boundary"] == {
        "individual_option_rows_included": False,
        "observations_are_binned_aggregates": True,
        "symbols_strikes_quotes_sizes_or_timestamps_included": False,
    }
    smiles = diagnostics["smiles"]
    assert [smile["smile_id"] for smile in smiles] == [
        "LO-30D-LISTED-SMILE",
        "LO-60D-LISTED-SMILE",
        "ON-45D-LISTED-SMILE",
        "ON-90D-LISTED-SMILE",
    ]
    assert [smile["market"] for smile in smiles] == [
        "WTI",
        "WTI",
        "Henry Hub",
        "Henry Hub",
    ]
    assert diagnostics["aggregate"]["listed_smiles"] == 4
    assert diagnostics["aggregate"]["fit_observations"] == 40
    assert sum(smile["n_observations"] for smile in smiles) == 40
    # A decimal-IV fit error around 0.005 must be published near 0.5 vol points,
    # not near 0.005 while carrying a misleading vol-point label.
    assert 0.10 < diagnostics["aggregate"]["weighted_rmse_vol_points"] < 5.0

    for smile in smiles:
        bins = smile["binned_observations"]
        assert sum(row["observations"] for row in bins) == smile["n_observations"]
        assert {row["option_side"] for row in bins} == {"PUT", "CALL"}
        assert all(row["observed_iv_vol_points"] > 10.0 for row in bins)
        for row in bins:
            assert row["residual_vol_points"] == pytest.approx(
                row["observed_iv_vol_points"] - row["fitted_iv_vol_points"],
                abs=2e-4,
            )

        curve_x = [row["log_moneyness"] for row in smile["fit_curve"]]
        assert len(curve_x) == 17
        assert np.all(np.diff(curve_x) > 0.0)
        assert all(row["fitted_iv_vol_points"] > 10.0 for row in smile["fit_curve"])
        assert 0.0 <= smile["fit_inside_iv_band_fraction"] <= 1.0
        assert 0.0 <= smile["composite_data_quality_score"] <= 1.0

    _assert_finite_numbers(diagnostics)

    repeated = build_current_surface_fit_diagnostics(
        panel.sample(frac=1.0, random_state=91),
        as_of=pd.Timestamp("2026-07-14", tz="Europe/Zurich"),
        bins=6,
        curve_points=17,
    )
    assert [row["smile_id"] for row in repeated["smiles"]] == [
        row["smile_id"] for row in smiles
    ]
    assert repeated["aggregate"] == diagnostics["aggregate"]


def test_current_surface_fit_rejects_an_as_of_without_snapshot_rows() -> None:
    panel = _snapshot_panel()

    with pytest.raises(
        SurfaceFitDiagnosticError,
        match="no option snapshot rows exist for requested as_of 2026-07-13",
    ):
        build_current_surface_fit_diagnostics(panel, as_of="2026-07-13")

