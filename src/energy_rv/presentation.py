from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TargetPlaybook:
    question: str
    market_read: str
    expression_to_investigate: str
    key_risks: tuple[str, ...]


TARGET_PLAYBOOKS = {
    "deep_tail_80_share_repricing": TargetPlaybook(
        question=(
            "Will the observed sub-80% downside-tail variance share revert toward its "
            "recent norm over the forecast horizon?"
        ),
        market_read=(
            "The fitted relationship is mean-reverting, not momentum: unusually low tail "
            "shares and recent declines have historically preceded a rebound. The measure "
            "is relative, so a forecast increase does not by itself say whether the far-put "
            "numerator rises or the body denominator falls."
        ),
        expression_to_investigate=(
            "First decompose forecast tail-share change into far-put and body variance. Only "
            "if absolute wing repricing supports the view should a vega-scaled downside-wing-"
            "versus-body package be mapped to listed strikes and checked against live quotes."
        ),
        key_risks=(
            "The quantity is an observed-strike, truncated-strip share, not a full-tail probability.",
            "Changing strike coverage can move the measured share without an economic repricing.",
            "The current feature evidence is retrospective and provisional, with no fully "
            "positive fixed-confirmation LOFO interval.",
            "A listed structure will also carry volatility-level, skew, convexity, and path risk.",
        ),
    ),
    "deep_tail_90_share_repricing": TargetPlaybook(
        question=(
            "Will the share of observed implied variance below 90% forward moneyness "
            "reprice over the forecast horizon?"
        ),
        market_read=(
            "This is a broader downside-tail state variable than the sub-80% measure and "
            "can move because either the wing or the rest of the observed strip reprices."
        ),
        expression_to_investigate=(
            "A put-wing package or a wing-versus-body comparison is the economic follow-up; "
            "the model output itself does not specify executable strikes or ratios."
        ),
        key_risks=(
            "The target is a relative share, so numerator and denominator effects can offset.",
            "Strike coverage, spreads, smile interpolation, and residual Greeks remain binding.",
        ),
    ),
    "residual_skew_repricing": TargetPlaybook(
        question=(
            "Will skew reprice after removing the contemporaneous regime relationship "
            "estimated from the panel?"
        ),
        market_read=(
            "This is a relative-value residual rather than an outright volatility-direction "
            "forecast. A large residual can be unusual without being a mispricing."
        ),
        expression_to_investigate=(
            "A defined-risk skew package, potentially versus another tenor or energy market, "
            "is the natural research candidate; hedge ratios must be rebuilt from live quotes."
        ),
        key_risks=(
            "The residual depends on the fitted regime model and is not a directly quoted instrument.",
            "All configured residual-skew horizons fail the post-hoc natural benchmark "
            "in Development and are downgraded to research-only.",
            "No individual dynamic residual-skew driver passes the full LOFO replication rule.",
        ),
    ),
}


DEFAULT_PLAYBOOK = TargetPlaybook(
    question="Will this option-surface quantity reprice over the selected horizon?",
    market_read="Treat the forecast as a surface-state research signal, not a trade recommendation.",
    expression_to_investigate=(
        "Map the target to listed strikes only after checking quote timing, liquidity, costs, and Greeks."
    ),
    key_risks=(
        "The forecast target need not map one-for-one to an executable option package.",
        "Model probability is not probability of profit.",
    ),
)


FEATURE_LABELS = {
    "target_current_value": "current target level",
    "deep_tail_variance_share_80_change_1": "sub-80% tail share: 1D change",
    "deep_tail_variance_share_80_change_3": "sub-80% tail share: 3D change",
    "deep_tail_variance_share_90_change_3": "sub-90% tail share: 3D change",
    "asset_is_gas": "market control: Henry Hub",
    "tenor_30": "tenor control: 30D",
    "tenor_60": "60D tenor control",
    "tenor_90": "90D tenor control",
    "atm_iv": "current ATM implied volatility",
    "atm_iv_change_3": "3-session ATM implied-volatility change",
    "atm_theta_per_vega": "ATM straddle theta per vega",
    "atm_iv_30": "30D ATM implied volatility",
    "atm_iv_60": "60D ATM implied volatility",
    "atm_iv_90": "90D ATM implied volatility",
    "bf25": "25-delta smile curvature",
    "bf25_change_3": "3-session 25-delta curvature change",
    "downside_skew": "25D put-minus-call downside skew",
    "rr25_change_3": "3-session call-minus-put RR25 change",
    "risk_reversal_vanna_per_gross_vega": "risk-reversal vanna per gross vega",
    "put_wing": "10D-put minus 25D-put wing steepness",
    "put_wing_change_3": "3-session put-wing steepness change",
    "put_wing_skew_vega_per_gross_vega": "put-wing skew sensitivity per gross vega",
    "relative_put_wing": "10D-versus-25D put-wing steepness",
    "residual_skew": "skew relative to its fitted regime",
    "risk_neutral_skew": "risk-neutral distribution skew",
    "atm_total_variance_curvature": "local ATM total-variance curvature",
    "tv_slope_30_90": "30D-to-90D total-variance slope",
    "tv_slope_30_90_change_3": "3-session total-variance-slope change",
    "spot_skew_beta": "recent spot/skew relationship",
    "futures_log_return": "latest underlying return",
    "realized_vol_20": "20-session realized volatility",
    "realized_vol_5": "5-session realized volatility",
    "realized_skew_20": "20-session realized return skew",
    "iv_minus_rv_20": "ATM implied minus 20-session realized volatility",
    "jump_proxy_20": "20-session jump proxy",
    "downside_semivariance_20": "20-session downside realized variance",
    "realized_kurtosis_20": "20-session return tail concentration",
    "cross_vol_residual": "cross-energy relative volatility residual",
    "cross_return_corr_60": "60-session cross-energy return correlation",
    "front_curve_slope": "front futures-curve slope",
    "eia_day": "EIA inventory-report day",
    "month_cos": "seasonal month position",
    "butterfly_volga_per_gross_vega": "butterfly convexity per gross vega",
}

BENCHMARK_LABELS = {
    "pit_asset_tenor_level_mean": "expanding prior mean for this market and tenor",
    "zero_residual_level": "reversion of the residual to zero",
    "zero_change": "no change from the current value",
    "historical_mean": "historical mean change",
}


def target_playbook(target: str) -> TargetPlaybook:
    return TARGET_PLAYBOOKS.get(str(target), DEFAULT_PLAYBOOK)


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(str(feature), str(feature).replace("_", " "))


def benchmark_label(benchmark: str) -> str:
    return BENCHMARK_LABELS.get(str(benchmark), str(benchmark).replace("_", " "))


def market_value_scale(target_unit: str) -> tuple[float, str]:
    if str(target_unit).casefold() == "share":
        return 100.0, "percentage points"
    return 1.0, str(target_unit)


def format_market_value(value: object, target_unit: str, *, change: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    if str(target_unit).casefold() == "share":
        return f"{number * 100:+.2f} pp" if change else f"{number * 100:.2f}%"
    sign = "+" if change else ""
    return f"{number:{sign}.5f}"


def sequential_evidence_funnel(metrics: pd.DataFrame) -> pd.DataFrame:
    """Build the ordered decision funnel without counting independent gates as sequential."""
    if metrics.empty:
        return pd.DataFrame(columns=["stage", "specifications", "share"])

    stages = [
        ("Development evidence", "development_gate"),
        ("Fixed-period confirmation", "holdout_confirmed"),
        ("Incremental benchmark edge", "incremental_edge_confirmed"),
        ("Asset / tenor robustness", "cluster_robust"),
    ]
    mask = pd.Series(True, index=metrics.index, dtype=bool)
    total = int(len(metrics))
    rows = [{"stage": "All specifications", "specifications": total, "share": 1.0}]
    for label, column in stages:
        values = metrics.get(column, pd.Series(False, index=metrics.index)).fillna(False)
        mask &= values.astype(bool)
        count = int(mask.sum())
        rows.append(
            {"stage": label, "specifications": count, "share": count / total if total else 0.0}
        )

    eligible = metrics.get("decision_model_eligible", pd.Series(False, index=metrics.index)).fillna(
        False
    )
    count = int(eligible.astype(bool).sum())
    rows.append(
        {
            "stage": "Final decision gate",
            "specifications": count,
            "share": count / total if total else 0.0,
        }
    )
    return pd.DataFrame(rows)


def rank_current_decisions(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Prefer interpretable, triggered research rows; never use the score as a live-trade rank."""
    if forecasts.empty:
        return forecasts.copy()
    ranked = forecasts.copy()
    if "decision_model_eligible" in ranked:
        ranked = ranked[ranked["decision_model_eligible"].fillna(False)]
    for column in ("live_driver_eligible", "current_trigger"):
        values = (
            ranked[column] if column in ranked else pd.Series(False, index=ranked.index, dtype=bool)
        )
        ranked[f"_{column}"] = values.fillna(False).astype(int)
    confidence = (
        ranked["confidence_score"]
        if "confidence_score" in ranked
        else pd.Series(0.0, index=ranked.index, dtype=float)
    )
    ranked["_confidence_score"] = pd.to_numeric(confidence, errors="coerce").fillna(0.0)
    ranked = ranked.sort_values(
        ["_live_driver_eligible", "_current_trigger", "_confidence_score"],
        ascending=[False, False, False],
        kind="stable",
    )
    return ranked.drop(columns=["_live_driver_eligible", "_current_trigger", "_confidence_score"])
