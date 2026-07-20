"""Build an aggregate, reviewer-friendly feature-importance summary.

The chart deliberately separates today's fitted-model attribution from validated
feature evidence.  It consumes the public trade-idea JSON, aggregates within classic
trade families, and never displays candidate identifiers or candidate-level values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "outputs" / "classic_trade_ideas.json"
DEFAULT_OUTPUT = ROOT / "docs" / "figures" / "feature_importance_summary.png"

FAMILY_SHORT_NAMES = {
    "atm_straddle": "ATM straddle",
    "risk_reversal_25d": "25D risk reversal",
    "butterfly_25d": "25D butterfly",
    "put_wing_10d_25d": "10D/25D put wing",
    "atm_calendar_30x90": "30x90 ATM calendar",
}

PROMOTED_LOFO_STATUSES = {"PROVISIONAL", "REPLICATED", "STRONG"}


def _bounded_number(value: Any, *, name: str, lower: float, upper: float) -> float:
    number = float(value)
    if not np.isfinite(number) or not lower <= number <= upper:
        raise ValueError(f"{name} must be finite and between {lower} and {upper}")
    return number


def load_feature_summary(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return family aggregates and evidence counts from the public candidate JSON."""

    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate JSON contains no candidates")

    rows: list[dict[str, Any]] = []
    promoted_feature_keys: set[tuple[str, str]] = set()
    for candidate in candidates:
        trade = candidate["trade"]
        feature = candidate["ranking"]["feature_importance"]
        family = str(trade["family"])

        surface_share = _bounded_number(
            feature["surface_importance_share"],
            name="surface importance share",
            lower=0.0,
            upper=1.0,
        )
        context_share = _bounded_number(
            feature["context_importance_share"],
            name="context importance share",
            lower=0.0,
            upper=1.0,
        )
        if not np.isclose(surface_share + context_share, 1.0, atol=1e-6):
            raise ValueError("surface and context importance shares must sum to one")

        rows.append(
            {
                "family": family,
                "family_label": FAMILY_SHORT_NAMES.get(
                    family, family.replace("_", " ").title()
                ),
                "feature_score": _bounded_number(
                    feature["score"], name="feature score", lower=0.0, upper=100.0
                ),
                "agreement": 100.0
                * _bounded_number(
                    feature["feature_agreement"],
                    name="feature agreement",
                    lower=0.0,
                    upper=1.0,
                ),
                "support": 100.0
                * _bounded_number(
                    feature["supporting_importance_share"],
                    name="supporting importance share",
                    lower=0.0,
                    upper=1.0,
                ),
                "surface": 100.0 * surface_share,
                "context": 100.0 * context_share,
                "evidence_badge": str(feature["evidence_badge"]),
            }
        )

        for effect in candidate.get("why_model_thinks", {}).get("local_effects", []):
            if str(effect.get("evidence_status")) in PROMOTED_LOFO_STATUSES:
                promoted_feature_keys.add((family, str(effect.get("market_input", "unknown"))))

    candidate_frame = pd.DataFrame(rows)
    family_frame = (
        candidate_frame.groupby(["family", "family_label"], as_index=False, sort=False)
        .agg(
            candidates=("feature_score", "size"),
            feature_score=("feature_score", "mean"),
            agreement=("agreement", "mean"),
            support=("support", "mean"),
            surface=("surface", "mean"),
            context=("context", "mean"),
        )
        .sort_values("feature_score", kind="stable")
        .reset_index(drop=True)
    )
    evidence = {
        "as_of": str(payload.get("as_of", "unknown")),
        "candidate_count": len(candidate_frame),
        "attribution_only_count": int(
            candidate_frame["evidence_badge"].eq("ATTRIBUTION_ONLY").sum()
        ),
        "promoted_lofo_feature_count": len(promoted_feature_keys),
    }
    return family_frame, evidence


def _style_axis(axis: plt.Axes) -> None:
    axis.set_facecolor("white")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", color="#e2e6ea", linewidth=0.8)
    axis.set_axisbelow(True)


def build_figure(input_path: Path, output_path: Path) -> Path:
    family_frame, evidence = load_feature_summary(input_path)
    y = np.arange(len(family_frame), dtype=float)

    figure = plt.figure(figsize=(17, 11), facecolor="#f4f6f8")
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=[1.18, 1.0],
        width_ratios=[1.17, 0.83],
        hspace=0.34,
        wspace=0.24,
    )
    attribution_axis = figure.add_subplot(grid[0, :])
    source_axis = figure.add_subplot(grid[1, 0])
    evidence_axis = figure.add_subplot(grid[1, 1])

    _style_axis(attribution_axis)
    attribution_axis.barh(
        y,
        family_frame["feature_score"],
        height=0.52,
        color="#35698f",
        alpha=0.94,
        label="Current Feature Importance Score",
    )
    attribution_axis.scatter(
        family_frame["agreement"],
        y + 0.13,
        marker="D",
        s=58,
        color="#162b3c",
        edgecolor="white",
        linewidth=0.7,
        zorder=4,
        label="Directional agreement",
    )
    attribution_axis.scatter(
        family_frame["support"],
        y - 0.13,
        marker="o",
        s=64,
        color="#f0a23a",
        edgecolor="white",
        linewidth=0.7,
        zorder=4,
        label="Supporting importance share",
    )
    for row_index, row in family_frame.iterrows():
        attribution_axis.text(
            min(float(row["feature_score"]) + 1.1, 97.2),
            float(row_index),
            f"{row['feature_score']:.1f}",
            va="center",
            fontsize=8.8,
            color="#24465f",
            weight="bold",
        )
    attribution_axis.set_yticks(y, labels=family_frame["family_label"], fontsize=10)
    attribution_axis.set_xlim(0, 103)
    attribution_axis.set_xlabel("Family mean (%)")
    attribution_axis.set_title(
        "1  Current model attribution — where today's fitted model leans",
        loc="left",
        fontsize=13,
        weight="bold",
        y=1.075,
        pad=0,
    )
    attribution_axis.text(
        0.0,
        1.015,
        "Bars combine current activation and directional agreement; markers show alignment. "
        "These are ranking diagnostics, not validated trading signals.",
        transform=attribution_axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.2,
        color="#56616c",
    )
    attribution_axis.legend(
        loc="lower right",
        frameon=False,
        ncol=3,
        fontsize=8.8,
        bbox_to_anchor=(1.0, -0.19),
    )

    _style_axis(source_axis)
    source_axis.barh(
        y,
        family_frame["surface"],
        height=0.58,
        color="#3f8f83",
        label="Surface features",
    )
    source_axis.barh(
        y,
        family_frame["context"],
        left=family_frame["surface"],
        height=0.58,
        color="#e6b35a",
        label="Non-surface context",
    )
    for row_index, row in family_frame.iterrows():
        surface = float(row["surface"])
        context = float(row["context"])
        if surface >= 13:
            source_axis.text(
                surface / 2,
                float(row_index),
                f"{surface:.0f}%",
                ha="center",
                va="center",
                fontsize=8.7,
                color="white",
                weight="bold",
            )
        if context >= 13:
            source_axis.text(
                surface + context / 2,
                float(row_index),
                f"{context:.0f}%",
                ha="center",
                va="center",
                fontsize=8.7,
                color="#4d3a16",
                weight="bold",
            )
    source_axis.set_yticks(y, labels=family_frame["family_label"], fontsize=9.2)
    source_axis.set_xlim(0, 100)
    source_axis.set_xlabel("Mean share of weighted feature importance")
    source_axis.set_title(
        "2  What type of information drives the attribution?",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=10,
    )
    source_axis.legend(loc="lower center", frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.24))

    evidence_axis.set_facecolor("white")
    evidence_axis.set_xticks([])
    evidence_axis.set_yticks([])
    for spine in evidence_axis.spines.values():
        spine.set_visible(False)
    evidence_axis.set_title(
        "3  Evidence status — has the feature signal earned promotion?",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=10,
    )

    candidate_count = int(evidence["candidate_count"])
    attribution_count = int(evidence["attribution_only_count"])
    promoted_count = int(evidence["promoted_lofo_feature_count"])
    evidence_axis.text(
        0.05,
        0.70,
        f"{attribution_count} / {candidate_count}",
        transform=evidence_axis.transAxes,
        fontsize=29,
        weight="bold",
        color="#35698f",
        va="center",
    )
    evidence_axis.text(
        0.05,
        0.57,
        "scorecards labelled\nATTRIBUTION_ONLY",
        transform=evidence_axis.transAxes,
        fontsize=10.3,
        color="#31404d",
        va="center",
    )
    evidence_axis.text(
        0.64,
        0.70,
        str(promoted_count),
        transform=evidence_axis.transAxes,
        fontsize=34,
        weight="bold",
        color="#b54a4a" if promoted_count == 0 else "#3f8f83",
        ha="center",
        va="center",
    )
    evidence_axis.text(
        0.64,
        0.57,
        "LOFO features promoted\nfor these scorecards",
        transform=evidence_axis.transAxes,
        fontsize=10.3,
        color="#31404d",
        ha="center",
        va="center",
    )
    evidence_axis.annotate(
        "does not imply",
        xy=(0.57, 0.70),
        xytext=(0.46, 0.70),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#8b5353",
        arrowprops={"arrowstyle": "-|>", "color": "#b76a6a", "lw": 1.3},
    )
    evidence_axis.text(
        0.05,
        0.32,
        "What the score can say",
        transform=evidence_axis.transAxes,
        fontsize=10,
        weight="bold",
        color="#31404d",
    )
    evidence_axis.text(
        0.05,
        0.24,
        "Which inputs currently push the fitted forecast toward a predefined trade side.",
        transform=evidence_axis.transAxes,
        fontsize=9.1,
        color="#4f5964",
        wrap=True,
    )
    evidence_axis.text(
        0.05,
        0.12,
        "What it cannot yet say",
        transform=evidence_axis.transAxes,
        fontsize=10,
        weight="bold",
        color="#8b3f3f",
    )
    evidence_axis.text(
        0.05,
        0.04,
        "That an individual feature is robust, causal, profitable or ready for live trading.",
        transform=evidence_axis.transAxes,
        fontsize=9.1,
        color="#4f5964",
        wrap=True,
    )

    figure.suptitle(
        f"Feature importance: current attribution vs validated evidence — as of {evidence['as_of']}",
        x=0.055,
        y=0.982,
        ha="left",
        fontsize=17,
        weight="bold",
        color="#1f2a33",
    )
    figure.text(
        0.055,
        0.943,
        "Family-level aggregation keeps the main review readable; detailed scorecard rows remain in the CSV.",
        ha="left",
        va="top",
        fontsize=9.7,
        color="#56616c",
    )
    figure.text(
        0.055,
        0.018,
        "Aggregation: arithmetic mean across current candidate templates within each trade family. "
        "The numeric score uses positive Development LOFO relevance weights × exact current Ridge contributions; "
        "promotion requires stricter resampling and later-period evidence.",
        ha="left",
        va="bottom",
        fontsize=8.4,
        color="#56616c",
    )
    figure.subplots_adjust(top=0.88, bottom=0.09, left=0.19, right=0.97)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    written = build_figure(args.input.resolve(), args.output.resolve())
    print(written)


if __name__ == "__main__":
    main()
