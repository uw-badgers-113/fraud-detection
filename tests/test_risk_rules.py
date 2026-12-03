import math

import pytest

import config
from risk_rules import explain_transaction, label_risk, score_transaction


def make_tx(**overrides):
    """A low-risk baseline transaction that triggers no rules (score 0)."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_baseline_scores_zero():
    assert explain_transaction(make_tx()) == (0, [])


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_label_risk_boundaries():
    assert label_risk(config.MEDIUM_RISK_MIN_SCORE - 1) == "low"
    assert label_risk(config.MEDIUM_RISK_MIN_SCORE) == "medium"
    assert label_risk(config.HIGH_RISK_MIN_SCORE - 1) == "medium"
    assert label_risk(config.HIGH_RISK_MIN_SCORE) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


# Each case: field, value just below a tier, value at the tier, expected points at the tier.
# These pin the corrected direction: every risk signal must ADD to the score.
@pytest.mark.parametrize(
    "field, below, at, points",
    [
        ("device_risk_score", 69, 70, 25),
        ("device_risk_score", 39, 40, 10),
        ("is_international", 0, 1, 15),
        ("amount_usd", 999.99, 1000, 25),
        ("amount_usd", 499.99, 500, 10),
        ("velocity_24h", 5, 6, 20),
        ("velocity_24h", 2, 3, 5),
        ("failed_logins_24h", 4, 5, 20),
        ("failed_logins_24h", 1, 2, 10),
        ("prior_chargebacks", 1, 2, 20),
        ("prior_chargebacks", 0, 1, 5),
    ],
)
def test_each_rule_adds_risk_at_its_boundary(field, below, at, points):
    score_below = score_transaction(make_tx(**{field: below}))
    score_at = score_transaction(make_tx(**{field: at}))
    assert score_at == points
    assert score_at > score_below


def test_high_risk_device_increases_score():
    assert score_transaction(make_tx(device_risk_score=85)) > score_transaction(make_tx())


def test_international_increases_score():
    assert score_transaction(make_tx(is_international=1)) > score_transaction(make_tx())


def test_high_velocity_increases_score():
    assert score_transaction(make_tx(velocity_24h=8)) > score_transaction(make_tx())


def test_prior_chargebacks_increase_score():
    assert score_transaction(make_tx(prior_chargebacks=3)) > score_transaction(make_tx())


def test_classic_fraud_pattern_is_high_risk():
    tx = make_tx(
        device_risk_score=81,
        is_international=1,
        amount_usd=1250,
        velocity_24h=6,
        failed_logins_24h=5,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_score_is_capped_at_max():
    tx = make_tx(
        device_risk_score=99,
        is_international=1,
        amount_usd=5000,
        velocity_24h=20,
        failed_logins_24h=10,
        prior_chargebacks=5,
    )
    assert score_transaction(tx) == config.SCORE_MAX


def test_reasons_explain_the_score():
    score, reasons = explain_transaction(make_tx(device_risk_score=75, is_international=1))
    assert score == 40
    assert reasons == ["device_risk_high", "international"]


@pytest.mark.parametrize("field", list(config.SCORING_RULES))
@pytest.mark.parametrize("missing", [None, math.nan, "not-a-number"])
def test_missing_value_never_lowers_risk(field, missing):
    score, reasons = explain_transaction(make_tx(**{field: missing}))
    assert score == config.MISSING_VALUE_POINTS
    assert reasons == [f"missing_{field}"]


@pytest.mark.parametrize("field", list(config.SCORING_RULES))
def test_missing_value_scores_higher_than_a_clean_value(field):
    # Guards against the original fail-open behaviour, independent of config values.
    assert score_transaction(make_tx(**{field: None})) > score_transaction(make_tx())


def test_absent_key_is_treated_as_missing():
    tx = make_tx()
    del tx["prior_chargebacks"]
    assert explain_transaction(tx) == (config.MISSING_VALUE_POINTS, ["missing_prior_chargebacks"])


@pytest.mark.parametrize("flag", [1, 1.0, "1", True])
def test_international_flag_accepts_common_encodings(flag):
    assert score_transaction(make_tx(is_international=flag)) == 15


# ---------------------------------------------------------------------------
# Happy path: realistic profiles
# ---------------------------------------------------------------------------

def test_typical_domestic_grocery_purchase_is_low_risk():
    tx = make_tx(device_risk_score=8, amount_usd=45.2, velocity_24h=1)
    assert score_transaction(tx) == 0
    assert label_risk(score_transaction(tx)) == "low"


def test_big_ticket_purchase_on_clean_account_is_medium_not_high():
    tx = make_tx(device_risk_score=55, amount_usd=2400)
    score, reasons = explain_transaction(tx)
    assert (score, label_risk(score)) == (35, "medium")
    assert reasons == ["device_risk_elevated", "amount_large"]


def test_account_takeover_pattern_without_large_amount_is_still_high():
    tx = make_tx(device_risk_score=83, is_international=1, amount_usd=75,
                 velocity_24h=10, failed_logins_24h=6)
    assert label_risk(score_transaction(tx)) == "high"


def test_points_from_different_rules_add_up():
    tx = make_tx(device_risk_score=45, amount_usd=600, velocity_24h=3, failed_logins_24h=2)
    assert score_transaction(tx) == 10 + 10 + 5 + 10


# ---------------------------------------------------------------------------
# Threshold boundaries: values just above a tier and between tiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field, value, points",
    [
        ("device_risk_score", 70.0001, 25),
        ("device_risk_score", 69.9999, 10),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 39.9999, 0),
        ("amount_usd", 1000.01, 25),
        ("amount_usd", 500.00, 10),
        ("velocity_24h", 100, 20),
        ("failed_logins_24h", 3, 10),
        ("prior_chargebacks", 50, 20),
        ("is_international", 0, 0),
    ],
)
def test_tier_selection_around_boundaries(field, value, points):
    assert score_transaction(make_tx(**{field: value})) == points


def test_only_the_strictest_matching_tier_counts():
    # 75 meets both the >=70 and >=40 tiers; only the 25-point tier applies.
    assert explain_transaction(make_tx(device_risk_score=75)) == (25, ["device_risk_high"])


@pytest.mark.parametrize("score, label", [(0, "low"), (29, "low"), (30, "medium"),
                                          (59, "medium"), (60, "high"), (100, "high")])
def test_label_risk_full_range(score, label):
    assert label_risk(score) == label


def test_label_risk_accepts_float_scores():
    assert label_risk(59.9) == "medium"
    assert label_risk(60.0) == "high"


# ---------------------------------------------------------------------------
# Score bounds and monotonicity (properties that must always hold)
# ---------------------------------------------------------------------------

_GRID = {
    "device_risk_score": [0, 39, 40, 69, 70, 100],
    "is_international": [0, 1],
    "amount_usd": [0, 499.99, 500, 999.99, 1000, 10_000],
    "velocity_24h": [0, 2, 3, 5, 6, 50],
    "failed_logins_24h": [0, 1, 2, 4, 5, 20],
    "prior_chargebacks": [0, 1, 2, 9],
}


@pytest.mark.parametrize("field", list(_GRID))
def test_raising_any_signal_never_lowers_the_score(field):
    for base in [make_tx(), make_tx(device_risk_score=50, amount_usd=700, velocity_24h=4)]:
        scores = [score_transaction({**base, field: v}) for v in _GRID[field]]
        assert scores == sorted(scores), f"{field} is not monotonic: {scores}"


def test_score_is_always_an_int_within_bounds():
    import itertools

    fields = list(_GRID)
    for values in itertools.product(*(_GRID[f][::2] for f in fields)):
        score = score_transaction(dict(zip(fields, values)))
        assert isinstance(score, int)
        assert config.SCORE_MIN <= score <= config.SCORE_MAX


def test_all_fields_missing_is_capped_and_flagged():
    score, reasons = explain_transaction({})
    assert score == min(len(config.SCORING_RULES) * config.MISSING_VALUE_POINTS, config.SCORE_MAX)
    assert reasons == [f"missing_{f}" for f in config.SCORING_RULES]


# ---------------------------------------------------------------------------
# Null and malformed inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["", "   ", "N/A", "null", "abc", [70], {}, object()])
def test_malformed_values_are_treated_as_missing(bad):
    assert explain_transaction(make_tx(device_risk_score=bad)) == (
        config.MISSING_VALUE_POINTS, ["missing_device_risk_score"])


def test_missing_value_plus_real_signal_add_together():
    score, reasons = explain_transaction(make_tx(amount_usd=None, device_risk_score=80))
    assert score == 25 + config.MISSING_VALUE_POINTS
    assert reasons == ["device_risk_high", "missing_amount_usd"]


def test_pandas_na_and_numpy_nan_are_missing():
    import numpy as np
    import pandas as pd

    for na in [np.nan, pd.NA, pd.NaT, np.float64("nan")]:
        assert explain_transaction(make_tx(velocity_24h=na))[1] == ["missing_velocity_24h"]


@pytest.mark.parametrize("value, points", [(" 70 ", 25), ("70", 25), ("7e1", 25), ("39.5", 0)])
def test_numeric_strings_are_parsed(value, points):
    assert score_transaction(make_tx(device_risk_score=value)) == points


def test_numpy_scalars_are_accepted():
    import numpy as np

    tx = make_tx(device_risk_score=np.int64(80), amount_usd=np.float64(1200.0),
                 is_international=np.int8(1))
    assert score_transaction(tx) == 25 + 25 + 15


def test_extra_fields_are_ignored():
    assert score_transaction(make_tx(customer_name="X", chargeback_within_60d=1)) == 0


def test_input_dict_is_not_modified():
    tx = make_tx(amount_usd=None)
    before = dict(tx)
    explain_transaction(tx)
    assert tx == before


@pytest.mark.parametrize("flag", [0, 0.0, "0", False])
def test_international_flag_off_encodings(flag):
    assert score_transaction(make_tx(is_international=flag)) == 0


def test_international_flag_text_values_are_treated_as_missing():
    # "Y"/"yes" are not numeric, so they are scored as missing (+10) rather than
    # silently ignored. If upstream starts sending Y/N, map it before scoring.
    assert explain_transaction(make_tx(is_international="Y"))[1] == ["missing_is_international"]


# ---------------------------------------------------------------------------
# Regression pins for current behaviour on out-of-range values.
# These document known gaps (review finding M3) so any change is deliberate.
# ---------------------------------------------------------------------------

def test_infinite_value_hits_top_tier():
    assert score_transaction(make_tx(amount_usd=float("inf"))) == 25


@pytest.mark.parametrize("field", ["amount_usd", "device_risk_score", "velocity_24h"])
def test_negative_values_currently_add_no_risk(field):
    # KNOWN GAP: a negative amount or score is invalid data but scores as safe.
    assert score_transaction(make_tx(**{field: -500})) == 0
    assert score_transaction(make_tx(**{field: float("-inf")})) == 0


def test_device_score_above_100_is_not_rejected():
    # KNOWN GAP: device_risk_score is documented as 0-100 but 250 is accepted.
    assert score_transaction(make_tx(device_risk_score=250)) == 25
