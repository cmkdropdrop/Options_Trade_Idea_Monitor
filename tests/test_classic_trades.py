from dataclasses import FrozenInstanceError

import pytest

from energy_rv.classic_trades import (
    CLASSIC_TEMPLATE_SOURCE,
    CLASSIC_TRADE_TEMPLATES,
    get_classic_trade_template,
    list_classic_trade_templates,
)

EXPECTED_TEMPLATE_IDS = {
    "atm_straddle",
    "risk_reversal_25d",
    "butterfly_25d",
    "put_wing_10d_25d",
    "atm_calendar_30x90",
}


def _legs(template_id: str) -> dict[str, object]:
    template = get_classic_trade_template(template_id)
    return {leg.role: leg for leg in template.legs}


def test_registry_contains_only_the_five_classical_families() -> None:
    assert set(CLASSIC_TRADE_TEMPLATES) == EXPECTED_TEMPLATE_IDS
    assert [template.template_id for template in list_classic_trade_templates()] == [
        "atm_straddle",
        "risk_reversal_25d",
        "butterfly_25d",
        "put_wing_10d_25d",
        "atm_calendar_30x90",
    ]


def test_every_template_is_self_describing_and_its_inputs_cover_all_legs() -> None:
    for template in CLASSIC_TRADE_TEMPLATES.values():
        assert template.source_label == CLASSIC_TEMPLATE_SOURCE
        assert "not model-generated" in template.source_label
        assert template.feature_formula
        assert template.positive_orientation.startswith("Positive means")
        assert len(template.description) > 40
        assert len(template.risks) >= 2

        required = {
            (requirement.field, requirement.tenor_dte)
            for requirement in template.required_surface_fields
        }
        assert required == {(leg.surface_field, leg.tenor_dte) for leg in template.legs}
        assert len({leg.role for leg in template.legs}) == len(template.legs)
        assert all(leg.feature_coefficient != 0.0 for leg in template.legs)
        assert all(leg.package_coefficient != 0 for leg in template.legs)


def test_atm_straddle_positive_orientation_is_long_call_and_put() -> None:
    legs = _legs("atm_straddle")

    assert set(legs) == {"atm_call", "atm_put"}
    assert {leg.option_kind for leg in legs.values()} == {"C", "P"}
    assert {leg.package_coefficient for leg in legs.values()} == {1}
    assert {leg.feature_coefficient for leg in legs.values()} == {0.5}
    assert {leg.strike_selector for leg in legs.values()} == {"atm"}


def test_risk_reversal_uses_explicit_put_minus_call_convention() -> None:
    template = get_classic_trade_template("risk_reversal_25d")
    legs = _legs(template.template_id)

    assert template.feature_formula == "25D downside risk reversal = put25_iv - call25_iv"
    assert legs["long_put_25d"].feature_coefficient == 1.0
    assert legs["long_put_25d"].package_coefficient == 1
    assert legs["short_call_25d"].feature_coefficient == -1.0
    assert legs["short_call_25d"].package_coefficient == -1
    assert {leg.target_abs_delta for leg in legs.values()} == {0.25}


def test_butterfly_separates_normalized_feature_from_integer_package() -> None:
    legs = _legs("butterfly_25d")

    assert [leg.feature_coefficient for leg in legs.values()] == [0.5, 0.5, -0.5, -0.5]
    assert [leg.package_coefficient for leg in legs.values()] == [1, 1, -1, -1]
    assert all(
        leg.package_coefficient == 2 * leg.feature_coefficient for leg in legs.values()
    )


def test_put_wing_is_long_10d_put_and_short_25d_put() -> None:
    legs = _legs("put_wing_10d_25d")

    assert legs["long_put_10d"].option_kind == "P"
    assert legs["long_put_10d"].target_abs_delta == 0.10
    assert legs["long_put_10d"].side == "long"
    assert legs["short_put_25d"].option_kind == "P"
    assert legs["short_put_25d"].target_abs_delta == 0.25
    assert legs["short_put_25d"].side == "short"


def test_30x90_calendar_is_long_far_vol_and_short_near_vol() -> None:
    template = get_classic_trade_template("atm_calendar_30x90")
    legs = _legs(template.template_id)

    assert {requirement.key for requirement in template.required_surface_fields} == {
        "atm_iv@30d",
        "atm_iv@90d",
    }
    assert {leg.tenor_dte for leg in legs.values()} == {30, 90}
    assert all(leg.side == "short" for role, leg in legs.items() if "near" in role)
    assert all(leg.side == "long" for role, leg in legs.items() if "far" in role)
    assert all(leg.expiry_role == "near" for role, leg in legs.items() if "near" in role)
    assert all(leg.expiry_role == "far" for role, leg in legs.items() if "far" in role)


def test_registry_and_template_definitions_are_immutable() -> None:
    with pytest.raises(TypeError):
        CLASSIC_TRADE_TEMPLATES["new"] = get_classic_trade_template("atm_straddle")  # type: ignore[index]

    with pytest.raises(FrozenInstanceError):
        get_classic_trade_template("atm_straddle").display_name = "changed"  # type: ignore[misc]


def test_unknown_template_id_fails_with_available_choices() -> None:
    with pytest.raises(KeyError, match="Unknown classic trade template.*atm_straddle"):
        get_classic_trade_template("unknown")
