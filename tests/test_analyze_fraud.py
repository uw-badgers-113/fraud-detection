import logging

import pandas as pd
import pytest

import config
from analyze_fraud import (
    load_inputs,
    score_transactions,
    summarize_alerts,
    summarize_results,
    validate_inputs,
)


@pytest.fixture
def inputs():
    return load_inputs()


def test_real_data_passes_validation(inputs):
    validate_inputs(*inputs)


def test_missing_required_column_raises(inputs):
    accounts, transactions, chargebacks = inputs
    with pytest.raises(ValueError, match="velocity_24h"):
        validate_inputs(accounts, transactions.drop(columns="velocity_24h"), chargebacks)


@pytest.mark.parametrize("table", ["accounts", "transactions", "chargebacks"])
def test_duplicate_keys_raise(inputs, table):
    frames = dict(zip(["accounts", "transactions", "chargebacks"], inputs))
    frames[table] = pd.concat([frames[table], frames[table].head(1)])
    with pytest.raises(ValueError, match="duplicate"):
        validate_inputs(frames["accounts"], frames["transactions"], frames["chargebacks"])


def test_orphan_chargeback_is_logged(inputs, caplog):
    accounts, transactions, chargebacks = inputs
    orphan = pd.DataFrame([{"transaction_id": 99999, "loss_amount_usd": 500.0}])
    with caplog.at_level(logging.WARNING):
        validate_inputs(accounts, transactions, pd.concat([chargebacks, orphan]))
    assert '"event": "chargebacks_without_transaction"' in caplog.text


def test_all_known_chargebacks_are_flagged(inputs):
    accounts, transactions, chargebacks = inputs
    scored = score_transactions(transactions, accounts)
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert set(fraud["risk_label"]) <= set(config.FLAGGED_LABELS)


def test_scored_frame_has_reasons(inputs):
    accounts, transactions, _ = inputs
    scored = score_transactions(transactions, accounts)
    row = scored.loc[scored["transaction_id"] == 50003].iloc[0]
    assert row["risk_label"] == "high"
    assert "device_risk_high" in row["risk_reasons"]


def test_unknown_account_is_scored_conservatively(inputs, caplog):
    accounts, transactions, _ = inputs
    extra = transactions.head(1).assign(transaction_id=99999, account_id=4242)
    with caplog.at_level(logging.WARNING):
        scored = score_transactions(pd.concat([transactions, extra]), accounts)
    row = scored.loc[scored["transaction_id"] == 99999].iloc[0]
    assert "missing_prior_chargebacks" in row["risk_reasons"]
    assert '"event": "missing_values_scored_conservatively"' in caplog.text


def test_high_risk_flags_are_logged(inputs, caplog):
    accounts, transactions, _ = inputs
    with caplog.at_level(logging.INFO):
        score_transactions(transactions, accounts)
    assert '"event": "high_risk_flagged"' in caplog.text
    assert config.RULES_VERSION in caplog.text


def test_summary_shows_every_label_in_severity_order():
    scored = pd.DataFrame(
        {"transaction_id": [1, 2], "amount_usd": [10.0, 20.0], "risk_label": ["low", "low"]}
    )
    chargebacks = pd.DataFrame({"transaction_id": [2], "loss_amount_usd": [20.0]})
    summary = summarize_results(scored, chargebacks)

    assert summary["risk_label"].tolist() == config.RISK_LABEL_ORDER
    empty = summary.set_index("risk_label").loc["high"]
    assert empty["transactions"] == 0
    assert empty["chargeback_rate"] == 0.0


def test_summary_reports_fraud_loss_dollars(inputs):
    accounts, transactions, chargebacks = inputs
    summary = summarize_results(score_transactions(transactions, accounts), chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["share_of_fraud_loss"].sum() == pytest.approx(1.0)
    assert summary["chargebacks"].sum() == len(chargebacks)


def test_duplicate_chargeback_cannot_inflate_summary(inputs):
    accounts, transactions, chargebacks = inputs
    scored = score_transactions(transactions, accounts)
    with pytest.raises(pd.errors.MergeError):
        summarize_results(scored, pd.concat([chargebacks, chargebacks.head(1)]))


def test_alert_summary_counts_caught_missed_and_false_positives():
    summary = pd.DataFrame(
        {
            "risk_label": ["low", "medium", "high"],
            "transactions": [10, 4, 3],
            "chargebacks": [1, 1, 3],
            "legit_transactions": [9, 3, 0],
            "fraud_loss_usd": [100.0, 200.0, 700.0],
        }
    )
    alerts = summarize_alerts(summary)
    assert alerts["flagged_transactions"] == 7
    assert alerts["fraud_caught"] == 4
    assert alerts["fraud_missed"] == 1
    assert alerts["false_positives"] == 3
    assert alerts["fraud_loss_caught_usd"] == 900.0
    assert alerts["fraud_loss_missed_usd"] == 100.0
    assert alerts["share_of_fraud_loss_caught"] == 0.9
