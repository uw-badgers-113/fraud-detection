"""Sanity checks on src/config.py so a bad edit to thresholds fails fast."""
import pytest

import config

SCORING_FIELDS = [
    "device_risk_score",
    "is_international",
    "amount_usd",
    "velocity_24h",
    "failed_logins_24h",
    "prior_chargebacks",
]


def test_every_expected_signal_has_a_rule():
    assert sorted(config.SCORING_RULES) == sorted(SCORING_FIELDS)


@pytest.mark.parametrize("field", list(config.SCORING_RULES))
def test_tiers_are_ordered_highest_first(field):
    # The scorer stops at the first tier met, so tiers must go from strictest to loosest.
    mins = [tier["min"] for tier in config.SCORING_RULES[field]]
    assert mins == sorted(mins, reverse=True)
    assert len(set(mins)) == len(mins)


@pytest.mark.parametrize("field", list(config.SCORING_RULES))
def test_every_tier_adds_risk_and_stricter_tiers_add_more(field):
    points = [tier["points"] for tier in config.SCORING_RULES[field]]
    assert all(p > 0 for p in points), "a risk signal must never lower the score"
    assert points == sorted(points, reverse=True)


def test_reason_codes_are_unique_and_not_reserved():
    reasons = [t["reason"] for tiers in config.SCORING_RULES.values() for t in tiers]
    assert len(reasons) == len(set(reasons))
    assert not any(r.startswith("missing_") for r in reasons)


def test_missing_value_points_are_positive():
    assert config.MISSING_VALUE_POINTS > 0


def test_label_thresholds_are_ordered_and_in_range():
    assert config.SCORE_MIN < config.MEDIUM_RISK_MIN_SCORE
    assert config.MEDIUM_RISK_MIN_SCORE < config.HIGH_RISK_MIN_SCORE
    assert config.HIGH_RISK_MIN_SCORE <= config.SCORE_MAX


def test_high_label_is_reachable():
    max_points = sum(tiers[0]["points"] for tiers in config.SCORING_RULES.values())
    assert min(max_points, config.SCORE_MAX) >= config.HIGH_RISK_MIN_SCORE


def test_label_lists_are_consistent():
    assert config.RISK_LABEL_ORDER == ["low", "medium", "high"]
    assert set(config.FLAGGED_LABELS) <= set(config.RISK_LABEL_ORDER)
    assert "low" not in config.FLAGGED_LABELS


def test_derived_feature_thresholds_track_scoring_rules():
    assert config.LARGE_AMOUNT_USD == config.SCORING_RULES["amount_usd"][0]["min"]
    login_mins = sorted(t["min"] for t in config.SCORING_RULES["failed_logins_24h"])
    assert config.LOGIN_PRESSURE_BINS[1:-1] == login_mins
    assert len(config.LOGIN_PRESSURE_LABELS) == len(config.LOGIN_PRESSURE_BINS) - 1


def test_rules_version_is_set():
    assert isinstance(config.RULES_VERSION, str) and config.RULES_VERSION
