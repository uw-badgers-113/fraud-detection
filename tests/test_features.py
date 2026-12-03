import logging

import pandas as pd
import pytest

from features import build_model_frame


def make_transactions(**overrides):
    row = {
        "transaction_id": 1,
        "account_id": 100,
        "amount_usd": 50.0,
        "device_risk_score": 10,
        "is_international": 0,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


ACCOUNTS = pd.DataFrame([{"account_id": 100, "prior_chargebacks": 0}])


def test_join_keeps_one_row_per_transaction():
    frame = build_model_frame(make_transactions(), ACCOUNTS)
    assert len(frame) == 1
    assert "_merge" not in frame.columns


def test_duplicate_account_rows_raise_instead_of_double_counting():
    duplicated = pd.concat([ACCOUNTS, ACCOUNTS])
    with pytest.raises(pd.errors.MergeError):
        build_model_frame(make_transactions(), duplicated)


def test_unknown_account_is_kept_and_logged(caplog):
    with caplog.at_level(logging.WARNING):
        frame = build_model_frame(make_transactions(account_id=999), ACCOUNTS)
    assert len(frame) == 1
    assert pd.isna(frame.loc[0, "prior_chargebacks"])
    assert '"event": "unknown_accounts"' in caplog.text
    assert "999" in caplog.text


@pytest.mark.parametrize(
    "failed_logins, expected",
    [(0, "none"), (1, "none"), (2, "low"), (4, "low"), (5, "high"), (150, "high")],
)
def test_login_pressure_matches_scoring_tiers(failed_logins, expected):
    frame = build_model_frame(make_transactions(failed_logins_24h=failed_logins), ACCOUNTS)
    assert frame.loc[0, "login_pressure"] == expected


def test_large_amount_flag_uses_config_threshold():
    frame = build_model_frame(make_transactions(amount_usd=1000), ACCOUNTS)
    assert frame.loc[0, "is_large_amount"] == 1
