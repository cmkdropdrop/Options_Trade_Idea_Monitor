from __future__ import annotations

import json

import numpy as np
import pandas as pd

from energy_rv.trade_labels import TradeLabelSettings, build_trade_labels


def _daily_market() -> tuple[pd.DataFrame, pd.DataFrame, list[pd.Timestamp]]:
    dates = list(pd.bdate_range("2026-01-05", periods=8))
    near_expiry = pd.Timestamp("2026-02-20")
    far_expiry = pd.Timestamp("2026-04-24")
    definitions = [
        ("N_P10", near_expiry, "P", 80.0, -0.10, 0.45, 1.10),
        ("N_P25", near_expiry, "P", 90.0, -0.25, 0.70, 1.70),
        ("N_P50", near_expiry, "P", 100.0, -0.50, 1.00, 3.10),
        ("N_C50", near_expiry, "C", 100.0, 0.50, 1.00, 3.20),
        ("N_C25_SELECTED", near_expiry, "C", 110.0, 0.25, 0.70, 1.80),
        ("N_C25_LATER", near_expiry, "C", 112.0, 0.40, 0.68, 1.55),
        ("F_P50", far_expiry, "P", 100.0, -0.50, 1.50, 6.10),
        ("F_C50", far_expiry, "C", 100.0, 0.50, 1.50, 6.20),
        ("F_P25", far_expiry, "P", 90.0, -0.25, 1.10, 4.30),
        ("F_C25", far_expiry, "C", 110.0, 0.25, 1.10, 4.40),
    ]
    option_rows: list[dict[str, object]] = []
    futures_rows: list[dict[str, object]] = []
    for day, date in enumerate(dates):
        start = pd.Timestamp(date).tz_localize("UTC") + pd.Timedelta(hours=18)
        end = start + pd.Timedelta(minutes=10)
        future_mid = 100.0 + 0.4 * day
        futures_rows.append(
            {
                "analysis_date": date,
                "raw_symbol": "CL_FIXED",
                "asset": "LO",
                "bid": future_mid - 0.01,
                "ask": future_mid + 0.01,
                "mid": future_mid,
                "ts_recv": end,
            }
        )
        for symbol, expiration, kind, strike, base_delta, vega, base_mid in definitions:
            delta = base_delta
            # A different call becomes closest to 25 delta after the signal.
            # Fixed-leg logic must nevertheless retain N_C25_SELECTED.
            if day >= 1 and symbol == "N_C25_SELECTED":
                delta = 0.40
            if day >= 1 and symbol == "N_C25_LATER":
                delta = 0.25
            shape_move = {
                "N_P10": 0.018,
                "N_P25": 0.010,
                "N_P50": 0.004,
                "N_C50": 0.006,
                "N_C25_SELECTED": 0.014,
                "N_C25_LATER": 0.002,
                "F_P50": 0.003,
                "F_C50": 0.004,
                "F_P25": 0.008,
                "F_C25": 0.009,
            }[symbol]
            mid = base_mid + shape_move * day
            option_rows.append(
                {
                    "analysis_date": date,
                    "snapshot_start_utc": start,
                    "snapshot_end_utc": end,
                    "ts_recv": end - pd.Timedelta(minutes=1),
                    "raw_symbol": symbol,
                    "asset": "LO",
                    "instrument_class": kind,
                    "strike_price": strike,
                    "expiration": expiration,
                    "dte": float((expiration - date).days),
                    "futures_price": future_mid,
                    "underlying": "CL_FIXED",
                    "unit_of_measure_qty": 1_000.0,
                    "bid": mid - 0.01,
                    "ask": mid + 0.01,
                    "mid": mid,
                    "delta": delta,
                    "vega": vega,
                }
            )
    return pd.DataFrame(option_rows), pd.DataFrame(futures_rows), dates


def _labels(tmp_path=None) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    options, futures, dates = _daily_market()
    output_path = tmp_path / "trade_labels.parquet" if tmp_path is not None else None
    labels = build_trade_labels(
        options,
        futures,
        settings=TradeLabelSettings(
            horizons=(3,),
            families=(
                "atm_straddle",
                "risk_reversal_25d",
                "butterfly_25d",
                "put_wing_10d_25d",
                "atm_calendar_30x90",
            ),
            tenors=(30,),
            option_fee_per_contract=1.50,
            futures_fee_per_contract=1.25,
        ),
        signal_dates=(dates[0],),
        assets=("LO",),
        output_path=output_path,
    )
    return labels, dates


def test_trade_labels_reconcile_and_cost_is_nonnegative() -> None:
    labels, _ = _labels()

    assert set(labels["trade_family"]) == {
        "atm_straddle",
        "risk_reversal_25d",
        "butterfly_25d",
        "put_wing_10d_25d",
        "atm_calendar_30x90",
    }
    assert labels["executable"].all()
    assert labels["cost_per_gross_vega"].ge(0).all()
    np.testing.assert_allclose(
        labels["long_net_pnl_per_gross_vega"],
        labels["gross_repricing_per_gross_vega"] - labels["cost_per_gross_vega"],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        labels["short_net_pnl_per_gross_vega"],
        -labels["gross_repricing_per_gross_vega"] - labels["cost_per_gross_vega"],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        labels["long_net_pnl_per_gross_vega"],
        labels["long_pnl_usd"] / labels["gross_vega_usd_per_vol_point"],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        labels["short_net_pnl_per_gross_vega"],
        labels["short_pnl_usd"] / labels["gross_vega_usd_per_vol_point"],
        rtol=0.0,
        atol=1e-12,
    )


def test_entry_is_delayed_and_exit_horizon_starts_at_entry() -> None:
    labels, dates = _labels()

    assert labels["chronology_pass"].all()
    assert labels["signal_date"].eq(dates[0]).all()
    assert labels["entry_date"].eq(dates[1]).all()
    assert labels["exit_date"].eq(dates[4]).all()
    assert labels["entry_delay_available_sessions"].eq(1).all()
    assert labels["delta_hedge_rebalances"].eq(2).all()
    assert all(
        pd.Timestamp(entry) > pd.Timestamp(signal)
        for signal, entry in zip(
            labels["signal_available_at"], labels["entry_observed_at"], strict=True
        )
    )


def test_signal_date_symbols_remain_fixed_when_entry_deltas_change() -> None:
    labels, _ = _labels()
    risk_reversal = labels[labels["trade_family"].eq("risk_reversal_25d")].iloc[0]
    symbols = [row["raw_symbol"] for row in json.loads(risk_reversal["leg_symbols_json"])]

    assert risk_reversal["fixed_contracts"]
    assert "N_C25_SELECTED" in symbols
    assert "N_C25_LATER" not in symbols


def test_risk_reversal_orientation_is_long_put_and_short_call() -> None:
    labels, _ = _labels()
    risk_reversal = labels[labels["trade_family"].eq("risk_reversal_25d")].iloc[0]
    coefficients = {
        row["raw_symbol"]: float(row["coefficient"])
        for row in json.loads(risk_reversal["leg_symbols_json"])
    }

    assert coefficients["N_P25"] > 0.0
    assert coefficients["N_C25_SELECTED"] < 0.0


def test_calendar_orientation_is_long_far_and_short_near_straddle() -> None:
    labels, _ = _labels()
    calendar = labels[labels["trade_family"].eq("atm_calendar_30x90")].iloc[0]
    coefficients = {
        row["raw_symbol"]: float(row["coefficient"])
        for row in json.loads(calendar["leg_symbols_json"])
    }

    assert coefficients["N_C50"] < 0.0
    assert coefficients["N_P50"] < 0.0
    assert coefficients["F_C50"] > 0.0
    assert coefficients["F_P50"] > 0.0


def test_builder_persists_the_same_auditable_rows(tmp_path) -> None:
    labels, _ = _labels(tmp_path)
    stored = pd.read_parquet(tmp_path / "trade_labels.parquet")

    assert stored["label_id"].tolist() == labels["label_id"].tolist()
    assert stored["leg_symbols_json"].tolist() == labels["leg_symbols_json"].tolist()
    assert stored["databento_requests"].eq(0).all()
