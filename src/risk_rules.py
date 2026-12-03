from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import config


def _as_number(value) -> Optional[float]:
    """Return value as a float, or None if it is missing or not numeric.

    Accepts ints, floats, bools and numeric strings such as "1".
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def explain_transaction(tx: Dict) -> Tuple[int, List[str]]:
    """Return (risk score 0-100, list of reason codes) for one transaction.

    Every rule in config.SCORING_RULES adds risk. A missing or unreadable
    field adds config.MISSING_VALUE_POINTS so bad data never lowers risk.
    """
    score = 0
    reasons: List[str] = []

    for field, tiers in config.SCORING_RULES.items():
        value = _as_number(tx.get(field))
        if value is None:
            score += config.MISSING_VALUE_POINTS
            reasons.append(f"missing_{field}")
            continue
        for tier in tiers:
            if value >= tier["min"]:
                score += tier["points"]
                reasons.append(tier["reason"])
                break

    score = max(config.SCORE_MIN, min(score, config.SCORE_MAX))
    return int(score), reasons


def score_transaction(tx: Dict) -> int:
    """Return a simple fraud risk score from 0 to 100."""
    score, _ = explain_transaction(tx)
    return score


def label_risk(score: int) -> str:
    if score >= config.HIGH_RISK_MIN_SCORE:
        return "high"
    if score >= config.MEDIUM_RISK_MIN_SCORE:
        return "medium"
    return "low"
