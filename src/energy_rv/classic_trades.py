"""Predefined mappings from option-surface quantities to classical structures.

This module is deliberately model-free.  A forecast may supply a direction for a
surface quantity, but it does not get to invent the corresponding option package.
The definitions below make that economic mapping explicit and auditable.

``feature_coefficient`` describes the normalized surface quantity.  The separate
``package_coefficient`` is the signed integer ratio of the listed option package.
Keeping both avoids silently changing the feature definition when a half-weighted
straddle or butterfly is converted to whole contracts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

OptionKind = Literal["C", "P"]
ExpiryRole = Literal["target", "near", "far"]
StrikeSelector = Literal["atm", "absolute_delta"]

CLASSIC_TEMPLATE_SOURCE: Final = (
    "Classical option-surface mapping (predefined; not model-generated)"
)


@dataclass(frozen=True, slots=True)
class SurfaceFieldRequirement:
    """One surface input needed to define a template's monitored quantity.

    ``tenor_dte=None`` means the tenor selected by the caller.  Fixed-tenor
    structures, such as the 30x90 calendar, state their tenor explicitly.
    """

    field: str
    tenor_dte: int | None = None

    def __post_init__(self) -> None:
        if not self.field.strip():
            raise ValueError("Surface field must not be blank")
        if self.tenor_dte is not None and self.tenor_dte <= 0:
            raise ValueError("Surface-field tenor_dte must be positive")

    @property
    def key(self) -> str:
        tenor = "target" if self.tenor_dte is None else f"{self.tenor_dte}d"
        return f"{self.field}@{tenor}"


@dataclass(frozen=True, slots=True)
class ClassicTradeLeg:
    """A listed-option role in a normalized feature and an integer package."""

    role: str
    option_kind: OptionKind
    expiry_role: ExpiryRole
    tenor_dte: int | None
    strike_selector: StrikeSelector
    target_abs_delta: float | None
    surface_field: str
    feature_coefficient: float
    package_coefficient: int

    def __post_init__(self) -> None:
        if not self.role.strip():
            raise ValueError("Leg role must not be blank")
        if self.tenor_dte is not None and self.tenor_dte <= 0:
            raise ValueError("Leg tenor_dte must be positive")
        if self.strike_selector == "atm" and self.target_abs_delta is not None:
            raise ValueError("ATM legs must not define target_abs_delta")
        if self.strike_selector == "absolute_delta":
            if self.target_abs_delta is None or not 0.0 < self.target_abs_delta < 1.0:
                raise ValueError("Delta-selected legs require target_abs_delta in (0, 1)")
        if not self.surface_field.strip():
            raise ValueError("Leg surface_field must not be blank")
        if self.feature_coefficient == 0.0:
            raise ValueError("feature_coefficient must be non-zero")
        if self.package_coefficient == 0:
            raise ValueError("package_coefficient must be non-zero")

    @property
    def side(self) -> Literal["long", "short"]:
        return "long" if self.package_coefficient > 0 else "short"


@dataclass(frozen=True, slots=True)
class ClassicTradeTemplate:
    """Auditable economic definition of one classical option structure."""

    template_id: str
    family: str
    display_name: str
    source_label: str
    feature_formula: str
    positive_orientation: str
    description: str
    required_surface_fields: tuple[SurfaceFieldRequirement, ...]
    legs: tuple[ClassicTradeLeg, ...]
    risks: tuple[str, ...]

    def __post_init__(self) -> None:
        text_fields = (
            self.template_id,
            self.family,
            self.display_name,
            self.source_label,
            self.feature_formula,
            self.positive_orientation,
            self.description,
        )
        if any(not value.strip() for value in text_fields):
            raise ValueError("Template text fields must not be blank")
        if not self.required_surface_fields:
            raise ValueError("Template requires at least one surface field")
        if not self.legs:
            raise ValueError("Template requires at least one leg")
        if len(self.risks) < 2 or any(not risk.strip() for risk in self.risks):
            raise ValueError("Template requires at least two stated risks")

        roles = [leg.role for leg in self.legs]
        if len(roles) != len(set(roles)):
            raise ValueError("Leg roles must be unique within a template")

        required = {(item.field, item.tenor_dte) for item in self.required_surface_fields}
        if len(required) != len(self.required_surface_fields):
            raise ValueError("Surface-field requirements must be unique")
        for leg in self.legs:
            if (leg.surface_field, leg.tenor_dte) not in required:
                raise ValueError(
                    f"Leg {leg.role!r} is not covered by required_surface_fields"
                )


def _surface(field: str, tenor_dte: int | None = None) -> SurfaceFieldRequirement:
    return SurfaceFieldRequirement(field=field, tenor_dte=tenor_dte)


def _leg(
    role: str,
    option_kind: OptionKind,
    surface_field: str,
    feature_coefficient: float,
    package_coefficient: int,
    *,
    target_abs_delta: float | None = None,
    tenor_dte: int | None = None,
    expiry_role: ExpiryRole = "target",
) -> ClassicTradeLeg:
    return ClassicTradeLeg(
        role=role,
        option_kind=option_kind,
        expiry_role=expiry_role,
        tenor_dte=tenor_dte,
        strike_selector="atm" if target_abs_delta is None else "absolute_delta",
        target_abs_delta=target_abs_delta,
        surface_field=surface_field,
        feature_coefficient=feature_coefficient,
        package_coefficient=package_coefficient,
    )


_TEMPLATES = (
    ClassicTradeTemplate(
        template_id="atm_straddle",
        family="atm_volatility",
        display_name="ATM straddle",
        source_label=CLASSIC_TEMPLATE_SOURCE,
        feature_formula="ATM IV = 0.5 * ATM call IV + 0.5 * ATM put IV",
        positive_orientation=(
            "Positive means ATM implied volatility is expected to rise: buy the ATM call "
            "and ATM put at the same expiry and strike."
        ),
        description=(
            "The simplest listed expression of an outright ATM-volatility view. The package "
            "starts close to delta neutral but retains gamma, theta and path dependence."
        ),
        required_surface_fields=(_surface("atm_iv"),),
        legs=(
            _leg("atm_call", "C", "atm_iv", 0.5, 1),
            _leg("atm_put", "P", "atm_iv", 0.5, 1),
        ),
        risks=(
            "Long premium and theta can outweigh a volatility rise if the move is too small or late.",
            "Delta changes as the underlying moves, so an initially neutral package needs active hedging.",
            "Wide option spreads and event-rich implied volatility can make entry expensive.",
        ),
    ),
    ClassicTradeTemplate(
        template_id="risk_reversal_25d",
        family="downside_skew",
        display_name="25-delta downside risk reversal",
        source_label=CLASSIC_TEMPLATE_SOURCE,
        feature_formula="25D downside risk reversal = put25_iv - call25_iv",
        positive_orientation=(
            "Positive means 25-delta put volatility is expected to richen versus 25-delta call "
            "volatility: buy the put and sell the call."
        ),
        description=(
            "A direct listed expression of the relative price of downside versus upside tail risk. "
            "The explicit put-minus-call convention avoids the sign ambiguity common in risk reversals."
        ),
        required_surface_fields=(_surface("put25_iv"), _surface("call25_iv")),
        legs=(
            _leg("long_put_25d", "P", "put25_iv", 1.0, 1, target_abs_delta=0.25),
            _leg("short_call_25d", "C", "call25_iv", -1.0, -1, target_abs_delta=0.25),
        ),
        risks=(
            "The package has material directional delta; vega matching alone does not neutralize it.",
            "The short call creates open-ended upside exposure unless it is capped or dynamically hedged.",
            "Smile dynamics can move both wings even when the quoted risk reversal is unchanged.",
        ),
    ),
    ClassicTradeTemplate(
        template_id="butterfly_25d",
        family="smile_curvature",
        display_name="25-delta butterfly",
        source_label=CLASSIC_TEMPLATE_SOURCE,
        feature_formula="25D butterfly = 0.5 * (put25_iv + call25_iv) - ATM IV",
        positive_orientation=(
            "Positive means both 25-delta wings are expected to richen versus the ATM body: "
            "buy both wings and sell the ATM straddle."
        ),
        description=(
            "A classical smile-curvature package. One listed 1:1:-1:-1 package represents two "
            "units of the half-weighted feature definition."
        ),
        required_surface_fields=(
            _surface("put25_iv"),
            _surface("call25_iv"),
            _surface("atm_iv"),
        ),
        legs=(
            _leg("long_put_25d", "P", "put25_iv", 0.5, 1, target_abs_delta=0.25),
            _leg("long_call_25d", "C", "call25_iv", 0.5, 1, target_abs_delta=0.25),
            _leg("short_atm_put", "P", "atm_iv", -0.5, -1),
            _leg("short_atm_call", "C", "atm_iv", -0.5, -1),
        ),
        risks=(
            "Wing and body vegas differ, so integer contracts require live vega-aware sizing.",
            "The short ATM body carries adverse gamma around the strike and can dominate path P&L.",
            "A parallel volatility shift can create residual vega even when curvature is unchanged.",
        ),
    ),
    ClassicTradeTemplate(
        template_id="put_wing_10d_25d",
        family="left_wing_slope",
        display_name="10-delta versus 25-delta put wing",
        source_label=CLASSIC_TEMPLATE_SOURCE,
        feature_formula="Put-wing steepness = put10_iv - put25_iv",
        positive_orientation=(
            "Positive means the far downside wing is expected to steepen: buy the 10-delta put "
            "and sell the 25-delta put at the same expiry."
        ),
        description=(
            "A focused downside-tail package that removes much of the broader 25-delta put level "
            "and isolates the slope between the 10- and 25-delta put nodes."
        ),
        required_surface_fields=(_surface("put10_iv"), _surface("put25_iv")),
        legs=(
            _leg("long_put_10d", "P", "put10_iv", 1.0, 1, target_abs_delta=0.10),
            _leg("short_put_25d", "P", "put25_iv", -1.0, -1, target_abs_delta=0.25),
        ),
        risks=(
            "10-delta options can be sparse and wide, making the measured wing sensitive to interpolation.",
            "Equal contracts are not equal vega; ratios must be rebuilt from live Greeks.",
            "A downside gap can create large nonlinear P&L and rapidly change both selected deltas.",
        ),
    ),
    ClassicTradeTemplate(
        template_id="atm_calendar_30x90",
        family="term_structure",
        display_name="30x90-day ATM calendar",
        source_label=CLASSIC_TEMPLATE_SOURCE,
        feature_formula="30x90 ATM spread = atm_iv_90d - atm_iv_30d",
        positive_orientation=(
            "Positive means 90-day ATM volatility is expected to richen versus 30-day ATM "
            "volatility: buy the 90-day straddle and sell the 30-day straddle."
        ),
        description=(
            "A relative-value volatility-term-structure package using fixed 30- and 90-day nodes. "
            "Listed expiries are proxies and should be vega-scaled rather than traded one-for-one."
        ),
        required_surface_fields=(_surface("atm_iv", 30), _surface("atm_iv", 90)),
        legs=(
            _leg(
                "short_near_atm_call",
                "C",
                "atm_iv",
                -0.5,
                -1,
                tenor_dte=30,
                expiry_role="near",
            ),
            _leg(
                "short_near_atm_put",
                "P",
                "atm_iv",
                -0.5,
                -1,
                tenor_dte=30,
                expiry_role="near",
            ),
            _leg(
                "long_far_atm_call",
                "C",
                "atm_iv",
                0.5,
                1,
                tenor_dte=90,
                expiry_role="far",
            ),
            _leg(
                "long_far_atm_put",
                "P",
                "atm_iv",
                0.5,
                1,
                tenor_dte=90,
                expiry_role="far",
            ),
        ),
        risks=(
            "Near and far expiries have different vega, gamma and theta, so equal contracts are not neutral.",
            "The near straddle expires first; there is no single static terminal payoff for the full package.",
            "Listed-expiry and underlying-roll basis can diverge from fixed 30- and 90-day surface nodes.",
        ),
    ),
)


CLASSIC_TRADE_TEMPLATES: Final[Mapping[str, ClassicTradeTemplate]] = MappingProxyType(
    {template.template_id: template for template in _TEMPLATES}
)


def get_classic_trade_template(template_id: str) -> ClassicTradeTemplate:
    """Return one predefined template, failing clearly for unknown identifiers."""

    try:
        return CLASSIC_TRADE_TEMPLATES[template_id]
    except KeyError as exc:
        available = ", ".join(CLASSIC_TRADE_TEMPLATES)
        raise KeyError(f"Unknown classic trade template {template_id!r}; choose from {available}") from exc


def list_classic_trade_templates() -> tuple[ClassicTradeTemplate, ...]:
    """Return all templates in stable presentation order."""

    return tuple(CLASSIC_TRADE_TEMPLATES.values())
