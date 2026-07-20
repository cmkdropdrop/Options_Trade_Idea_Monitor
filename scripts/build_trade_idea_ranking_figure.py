"""Build the public, candidate-anonymous two-score ranking overview.

The figure consumes only the public candidate JSON. Individual points remain visible so
the score balance is honest, but Candidate IDs, ranks, markets, tenors and exact row labels
are deliberately omitted. Exact results belong in ``classic_trade_ideas.csv``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "outputs" / "classic_trade_ideas.json"
DEFAULT_OUTPUT = ROOT / "docs" / "figures" / "trade_idea_ranking.png"

FAMILY_SHORT_NAMES = {
    "atm_straddle": "ATM straddle",
    "risk_reversal_25d": "25D risk reversal",
    "butterfly_25d": "25D butterfly",
    "put_wing_10d_25d": "10D/25D put wing",
    "atm_calendar_30x90": "30x90 ATM calendar",
}

FAMILY_COLORS = {
    "atm_straddle": "#4575b4",
    "risk_reversal_25d": "#d73027",
    "butterfly_25d": "#7b3294",
    "put_wing_10d_25d": "#1a9850",
    "atm_calendar_30x90": "#f0a33a",
}


def _score(value: Any, *, field: str) -> float:
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 100.0:
        raise ValueError(f"{field} must be finite and between 0 and 100")
    return result


def load_ranking_summary(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return anonymous candidate scores, family aggregates and public evidence counts."""

    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidate JSON contains no candidates")

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        trade = candidate["trade"]
        ranking = candidate["ranking"]
        family = str(trade["family"])
        rows.append(
            {
                "rank": int(ranking["rank"]),
                "family": family,
                "family_label": FAMILY_SHORT_NAMES.get(
                    family, family.replace("_", " ").title()
                ),
                "feature": _score(
                    ranking["feature_importance_score"], field="feature score"
                ),
                "risk_reward": _score(
                    ranking["risk_reward_score"], field="risk/reward score"
                ),
                "overall": _score(ranking["overall_score"], field="overall score"),
                "feature_badge": str(
                    ranking["feature_importance"]["evidence_badge"]
                ),
                "status": str(candidate["decision_status"]),
            }
        )
    frame = pd.DataFrame(rows).sort_values("rank", kind="stable").reset_index(drop=True)
    if sorted(frame["rank"].tolist()) != list(range(1, len(frame) + 1)):
        raise ValueError("candidate ranks must be unique and contiguous")

    family = (
        frame.groupby(["family", "family_label"], as_index=False, sort=False)
        .agg(
            candidates=("overall", "size"),
            minimum=("overall", "min"),
            q25=("overall", lambda values: float(values.quantile(0.25))),
            median=("overall", "median"),
            q75=("overall", lambda values: float(values.quantile(0.75))),
            maximum=("overall", "max"),
        )
        .sort_values("median", kind="stable")
        .reset_index(drop=True)
    )
    evidence = {
        "as_of": str(payload.get("as_of", "unknown")),
        "candidate_count": len(frame),
        "review_count": int(frame["status"].eq("REVIEW_CANDIDATE").sum()),
        "no_trade_count": int(frame["status"].eq("NO_TRADE").sum()),
        "attribution_only_count": int(
            frame["feature_badge"].eq("ATTRIBUTION_ONLY").sum()
        ),
    }
    return frame, family, evidence


def _style_axis(axis: plt.Axes) -> None:
    axis.set_facecolor("white")
    axis.grid(color="#e1e5e9", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def build_figure(input_path: Path, output_path: Path) -> Path:
    frame, family_summary, evidence = load_ranking_summary(input_path)

    figure, (map_axis, family_axis) = plt.subplots(
        1,
        2,
        figsize=(17, 8.8),
        gridspec_kw={"width_ratios": [1.13, 0.87], "wspace": 0.24},
    )
    figure.patch.set_facecolor("#f4f6f8")
    _style_axis(map_axis)
    _style_axis(family_axis)

    grid = np.linspace(0.2, 100.0, 240)
    risk_grid, feature_grid = np.meshgrid(grid, grid)
    overall_grid = 2.0 * risk_grid * feature_grid / (risk_grid + feature_grid)
    contours = map_axis.contour(
        risk_grid,
        feature_grid,
        overall_grid,
        levels=[5, 10, 20, 30, 40],
        colors="#aeb6bf",
        linewidths=0.8,
        linestyles="--",
        zorder=1,
    )
    map_axis.clabel(contours, inline=True, fmt=lambda level: f"Overall {level:.0f}", fontsize=7.5)

    for family, family_rows in frame.groupby("family", sort=False):
        map_axis.scatter(
            family_rows["risk_reward"],
            family_rows["feature"],
            s=92,
            alpha=0.84,
            edgecolor="white",
            linewidth=0.9,
            color=FAMILY_COLORS.get(family, "#777777"),
            label=FAMILY_SHORT_NAMES.get(family, family.replace("_", " ").title()),
            zorder=3,
        )
    map_axis.set_xlim(-2, 102)
    map_axis.set_ylim(-2, 102)
    map_axis.set_xlabel("Model-independent Risk/Reward Score")
    map_axis.set_ylabel("Current Feature Importance Score")
    map_axis.set_title(
        "All ideas, anonymous — two independent score dimensions",
        loc="left",
        fontsize=12.5,
        weight="bold",
        pad=14,
    )
    map_axis.legend(loc="upper right", frameon=False, fontsize=8.4)

    y = np.arange(len(family_summary), dtype=float)
    for row_index, row in family_summary.iterrows():
        color = FAMILY_COLORS.get(str(row["family"]), "#777777")
        center = float(row_index)
        family_axis.hlines(
            center,
            float(row["minimum"]),
            float(row["maximum"]),
            color=color,
            linewidth=2.0,
            alpha=0.75,
        )
        family_axis.add_patch(
            Rectangle(
                (float(row["q25"]), center - 0.20),
                max(float(row["q75"] - row["q25"]), 0.15),
                0.40,
                facecolor=color,
                edgecolor="white",
                linewidth=0.8,
                alpha=0.78,
            )
        )
        family_axis.scatter(
            [float(row["median"])],
            [center],
            marker="D",
            s=47,
            color="#20252b",
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
        family_axis.text(
            float(row["maximum"]) + 0.7,
            center,
            f"{row['minimum']:.1f}–{row['maximum']:.1f}",
            va="center",
            fontsize=8.5,
            color="#4f5964",
        )
    family_axis.set_yticks(y, labels=family_summary["family_label"], fontsize=9.3)
    current_max = max(45.0, float(family_summary["maximum"].max()) + 8.0)
    family_axis.set_xlim(0.0, current_max)
    family_axis.set_xlabel("Observed Overall Score range (harmonic mean)")
    family_axis.set_title(
        "Family-level Overall Score distributions",
        loc="left",
        fontsize=12.5,
        weight="bold",
        pad=14,
    )
    family_axis.spines["left"].set_visible(False)
    family_axis.text(
        0.0,
        -0.16,
        "Line = min/max · box = interquartile range · diamond = median",
        transform=family_axis.transAxes,
        fontsize=8.5,
        color="#56616c",
    )

    figure.suptitle(
        f"Classic energy-option trade scoring — family view as of {evidence['as_of']}",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    figure.text(
        0.055,
        0.945,
        (
            f"{evidence['candidate_count']} predefined ideas · "
            f"{evidence['review_count']} review candidates · "
            f"{evidence['no_trade_count']} NO_TRADE · "
            f"{evidence['attribution_only_count']} ATTRIBUTION_ONLY"
        ),
        ha="left",
        fontsize=10.2,
        color="#4f5964",
    )
    figure.text(
        0.055,
        0.012,
        (
            "Points deliberately have no Candidate IDs, ranks, markets, tenors or exact labels. "
            "Ranking prioritizes research review and never overrides validation gates; exact rows are in CSV."
        ),
        ha="left",
        fontsize=8.6,
        color="#4f5964",
    )
    figure.subplots_adjust(top=0.90, bottom=0.10, left=0.08, right=0.98)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
        facecolor=figure.get_facecolor(),
    )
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
