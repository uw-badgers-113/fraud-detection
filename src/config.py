"""Fraud scoring configuration.

Every threshold and point value used to score transactions lives here, so
fraud operations can review and tune them in one place. Bump RULES_VERSION
whenever a number changes; it is written to the logs on every run so results
can be traced back to the rules that produced them.
"""
from __future__ import annotations

RULES_VERSION = "2026-12-03.1"

# ---------------------------------------------------------------------------
# Scoring rules
# ---------------------------------------------------------------------------
# For each field, tiers are checked from the top. The first tier whose "min"
# the value meets (value >= min) adds its points; later tiers are skipped.
# Every rule ADDS risk: a higher value never lowers the score.
SCORING_RULES = {
    "device_risk_score": [
        {"min": 70, "points": 25, "reason": "device_risk_high"},
        {"min": 40, "points": 10, "reason": "device_risk_elevated"},
    ],
    # is_international is a 0/1 flag, so "min": 1 means "flag is set".
    "is_international": [
        {"min": 1, "points": 15, "reason": "international"},
    ],
    "amount_usd": [
        {"min": 1000, "points": 25, "reason": "amount_large"},
        {"min": 500, "points": 10, "reason": "amount_elevated"},
    ],
    "velocity_24h": [
        {"min": 6, "points": 20, "reason": "velocity_high"},
        {"min": 3, "points": 5, "reason": "velocity_elevated"},
    ],
    "failed_logins_24h": [
        {"min": 5, "points": 20, "reason": "failed_logins_high"},
        {"min": 2, "points": 10, "reason": "failed_logins_elevated"},
    ],
    "prior_chargebacks": [
        {"min": 2, "points": 20, "reason": "prior_chargebacks_multiple"},
        {"min": 1, "points": 5, "reason": "prior_chargeback_single"},
    ],
}

# A missing or unreadable value must never make a transaction look safer.
# Each missing scoring field adds these points (reason "missing_<field>").
MISSING_VALUE_POINTS = 10

# Final score is clipped to this range.
SCORE_MIN = 0
SCORE_MAX = 100

# ---------------------------------------------------------------------------
# Risk labels
# ---------------------------------------------------------------------------
HIGH_RISK_MIN_SCORE = 60
MEDIUM_RISK_MIN_SCORE = 30

# Order used in every report (least to most severe).
RISK_LABEL_ORDER = ["low", "medium", "high"]

# Labels that send a transaction to analyst review. Fraud in any other label
# counts as "missed"; legitimate transactions in these labels are false positives.
FLAGGED_LABELS = ["medium", "high"]

# ---------------------------------------------------------------------------
# Derived features (informational; not used in the score)
# ---------------------------------------------------------------------------
LARGE_AMOUNT_USD = SCORING_RULES["amount_usd"][0]["min"]

# failed_logins_24h buckets, aligned with the failed_logins scoring tiers:
# none = 0-1, low = 2-4, high = 5+
LOGIN_PRESSURE_BINS = [float("-inf"), 2, 5, float("inf")]
LOGIN_PRESSURE_LABELS = ["none", "low", "high"]
