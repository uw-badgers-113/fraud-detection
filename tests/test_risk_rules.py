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


def test_absent_key_is_treated_as_missing():
    tx = make_tx()
    del tx["prior_chargebacks"]
    assert explain_transaction(tx) == (config.MISSING_VALUE_POINTS, ["missing_prior_chargebacks"])


@pytest.mark.parametrize("flag", [1, 1.0, "1", True])
def test_international_flag_accepts_common_encodings(flag):
    assert score_transaction(make_tx(is_international=flag)) == 15
