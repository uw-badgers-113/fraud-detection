"""Regression snapshot of current scoring on the checked-in data.

If a rule, threshold or point value changes, these tests fail and show
exactly which transactions moved. That is intended: update the snapshot
only after fraud ops agrees the new results are correct, and bump
config.RULES_VERSION at the same time.
"""
import pandas as pd
import pytest

import config
from analyze_fraud import score_transactions, summarize_alerts, summarize_results

# (transaction_id, risk_score, risk_label, risk_reasons) for rules version below.
SNAPSHOT_RULES_VERSION = "2026-12-03.1"
EXPECTED_SCORES = [
    (50001, 0, "low", ""),
    (50002, 25, "low", "device_risk_elevated;amount_elevated;prior_chargeback_single"),
    (50003, 100, "high", "device_risk_high;international;amount_large;velocity_high;failed_logins_high"),
    (50004, 20, "low", "prior_chargebacks_multiple"),
    (50005, 35, "medium", "device_risk_elevated;amount_large"),
    (50006, 100, "high", "device_risk_high;international;velocity_high;failed_logins_high;prior_chargebacks_multiple"),
    (50007, 5, "low", "prior_chargeback_single"),
    (50008, 50, "medium", "device_risk_elevated;international;amount_elevated;velocity_elevated;failed_logins_elevated"),
    (50009, 20, "low", "prior_chargebacks_multiple"),
    (50010, 25, "low", "device_risk_elevated;amount_elevated;velocity_elevated"),
    (50011, 100, "high", "device_risk_high;international;amount_large;velocity_high;failed_logins_high;prior_chargeback_single"),
    (50012, 0, "low", ""),
    (50013, 80, "high", "device_risk_high;international;velocity_high;failed_logins_high"),
    (50014, 100, "high", "device_risk_high;international;velocity_high;failed_logins_high;prior_chargebacks_multiple"),
    (50015, 80, "high", "device_risk_high;international;amount_elevated;velocity_high;failed_logins_elevated"),
    (50016, 5, "low", "prior_chargeback_single"),
    (50017, 30, "medium", "amount_elevated;prior_chargebacks_multiple"),
    (50018, 35, "medium", "device_risk_elevated;amount_large"),
    (50019, 85, "high", "device_risk_high;international;velocity_high;failed_logins_high;prior_chargeback_single"),
    (50020, 0, "low", ""),
]

EXPECTED_SUMMARY = pd.DataFrame(
    {
        "risk_label": ["low", "medium", "high"],
        "transactions": [9, 4, 7],
        "total_amount_usd": [2117.09, 5780.00, 4234.98],
        "avg_amount_usd": [2117.09 / 9, 1445.00, 4234.98 / 7],
        "chargebacks": [0, 1, 7],
        "chargeback_rate": [0.0, 0.25, 1.0],
        "legit_transactions": [9, 3, 0],
        "fraud_loss_usd": [0.0, 620.00, 4234.98],
        "share_of_fraud_loss": [0.0, 620.00 / 4854.98, 4234.98 / 4854.98],
    }
)

EXPECTED_ALERTS = {
    "flagged_transactions": 11,
    "fraud_caught": 8,
    "fraud_missed": 0,
    "false_positives": 3,
    "fraud_loss_caught_usd": 4854.98,
    "fraud_loss_missed_usd": 0.0,
    "share_of_fraud_loss_caught": 1.0,
}


@pytest.fixture
def scored(real_inputs):
    accounts, transactions, _ = real_inputs
    return score_transactions(transactions, accounts)


def test_snapshot_matches_rules_version():
    assert config.RULES_VERSION == SNAPSHOT_RULES_VERSION, (
        "Rules version changed: re-check and update the regression snapshot."
    )


def test_per_transaction_scores_match_snapshot(scored):
    actual = list(
        scored[["transaction_id", "risk_score", "risk_label", "risk_reasons"]]
        .sort_values("transaction_id")
        .itertuples(index=False, name=None)
    )
    mismatches = [(e, a) for e, a in zip(EXPECTED_SCORES, actual) if e != a]
    assert len(actual) == len(EXPECTED_SCORES)
    assert not mismatches, "Changed (expected, actual):\n" + "\n".join(map(str, mismatches))


def test_summary_matches_snapshot(scored, real_inputs):
    summary = summarize_results(scored, real_inputs[2])
    pd.testing.assert_frame_equal(summary, EXPECTED_SUMMARY, check_dtype=False, atol=1e-9)


def test_alert_headline_matches_snapshot(scored, real_inputs):
    assert summarize_alerts(summarize_results(scored, real_inputs[2])) == EXPECTED_ALERTS


def test_printed_top_ten_matches_snapshot(data_dir, capsys):
    import analyze_fraud

    analyze_fraud.main()
    out = capsys.readouterr().out
    table = out.split("Top 10 scored transactions")[1].split("Risk summary")[0]
    ids = [int(line.split()[0]) for line in table.strip().splitlines()[1:]]
    assert ids == [50011, 50003, 50006, 50014, 50019, 50015, 50013, 50008, 50018, 50005]
