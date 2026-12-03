"""End-to-end tests: CSV files in, report and logs out."""
import json
import logging
import os
import subprocess
import sys

import pandas as pd
import pytest

import analyze_fraud
import config
from conftest import REPO_ROOT


def run_main(capsys):
    analyze_fraud.main()
    return capsys.readouterr()


def log_events(caplog):
    """Parse our JSON log lines into dicts."""
    events = []
    for record in caplog.records:
        try:
            events.append(json.loads(record.getMessage()))
        except json.JSONDecodeError:
            pass
    return events


# ---------------------------------------------------------------------------
# Running the real script
# ---------------------------------------------------------------------------

def test_script_runs_from_command_line():
    result = subprocess.run(
        [sys.executable, "src/analyze_fraud.py"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "FRAUD_LOG_LEVEL": "INFO"},
    )
    assert result.returncode == 0, result.stderr
    # Business report on stdout
    for heading in ["Top 10 scored transactions", "Risk summary", "Alert performance"]:
        assert heading in result.stdout
    assert "Fraud caught:   8 transactions, $4,854.98" in result.stdout
    assert "False positives (legit transactions flagged): 3" in result.stdout
    # Structured logs on stderr, never mixed into the report
    assert '"event": "scoring_complete"' in result.stderr
    assert '"event"' not in result.stdout


def test_script_is_deterministic_across_runs():
    def run():
        return subprocess.run(
            [sys.executable, "src/analyze_fraud.py"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        ).stdout

    assert run() == run()


def test_debug_level_logs_every_transaction():
    result = subprocess.run(
        [sys.executable, "src/analyze_fraud.py"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "FRAUD_LOG_LEVEL": "DEBUG"},
    )
    assert result.returncode == 0
    assert result.stderr.count('"event": "transaction_scored"') == 20


# ---------------------------------------------------------------------------
# main() against edited copies of the input files
# ---------------------------------------------------------------------------

def test_main_on_real_data_logs_decision_points(data_dir, capsys, caplog):
    with caplog.at_level(logging.INFO):
        run_main(capsys)
    events = {e["event"]: e for e in log_events(caplog)}

    assert events["inputs_loaded"] == {
        "event": "inputs_loaded", "accounts": 12, "transactions": 20, "chargebacks": 8}
    assert events["scoring_complete"]["rules_version"] == config.RULES_VERSION
    assert events["scoring_complete"]["label_counts"] == {"low": 9, "medium": 4, "high": 7}
    assert events["alert_summary"]["fraud_missed"] == 0
    assert sum(e["event"] == "high_risk_flagged" for e in log_events(caplog)) == 7
    assert "unknown_accounts" not in events


def test_row_order_in_input_files_does_not_change_results(data_dir, capsys):
    baseline = run_main(capsys).out
    for name in ["accounts.csv", "transactions.csv", "chargebacks.csv"]:
        path = data_dir / name
        pd.read_csv(path).sample(frac=1, random_state=7).to_csv(path, index=False)
    assert run_main(capsys).out == baseline


def test_tied_transactions_print_in_the_same_order_regardless_of_file_order(data_dir, capsys):
    # Three transactions with identical score and amount: only the
    # transaction_id tie-break keeps their order stable.
    path = data_dir / "transactions.csv"
    tx = pd.read_csv(path)
    template = tx[tx["transaction_id"] == 50011]
    copies = [template.assign(transaction_id=i) for i in (60003, 60002)]
    pd.concat([tx, *copies]).to_csv(path, index=False)
    forward = run_main(capsys).out

    pd.read_csv(path).iloc[::-1].to_csv(path, index=False)
    backward = run_main(capsys).out

    assert forward == backward
    table = forward.split("Risk summary")[0]
    assert table.index("50011") < table.index("60002") < table.index("60003")


def test_unknown_account_flows_through_pipeline(data_dir, capsys, caplog):
    path = data_dir / "transactions.csv"
    tx = pd.read_csv(path)
    extra = tx[tx["transaction_id"] == 50001].assign(transaction_id=60001, account_id=9999)
    pd.concat([tx, extra]).to_csv(path, index=False)

    with caplog.at_level(logging.WARNING):
        out = run_main(capsys).out
    events = {e["event"]: e for e in log_events(caplog)}

    assert events["unknown_accounts"]["account_ids"] == [9999]
    assert events["missing_values_scored_conservatively"]["counts"] == {
        "missing_prior_chargebacks": 1}
    assert "Transactions flagged for review: 11" in out  # 0 + 10 missing = still low


def test_blank_cells_are_scored_conservatively_not_as_safe(data_dir, capsys, caplog):
    path = data_dir / "transactions.csv"
    tx = pd.read_csv(path)
    # Blank out the device score on a known fraud transaction.
    tx.loc[tx["transaction_id"] == 50003, "device_risk_score"] = None
    tx.to_csv(path, index=False)

    with caplog.at_level(logging.WARNING):
        accounts, transactions, _ = analyze_fraud.load_inputs()
        scored = analyze_fraud.score_transactions(transactions, accounts)
    row = scored.set_index("transaction_id").loc[50003]
    assert "missing_device_risk_score" in row["risk_reasons"]
    assert row["risk_label"] == "high"


def test_orphan_chargeback_is_reported_but_run_completes(data_dir, capsys, caplog):
    path = data_dir / "chargebacks.csv"
    cb = pd.read_csv(path)
    orphan = pd.DataFrame([{"transaction_id": 77777, "chargeback_date": "2026-03-15",
                            "chargeback_reason": "fraud_claim", "loss_amount_usd": 300.0}])
    pd.concat([cb, orphan]).to_csv(path, index=False)

    with caplog.at_level(logging.WARNING):
        out = run_main(capsys).out
    events = {e["event"]: e for e in log_events(caplog)}
    assert events["chargebacks_without_transaction"]["loss_amount_usd"] == 300.0
    assert "Fraud caught:   8 transactions" in out


@pytest.mark.parametrize(
    "file_name, column",
    [("transactions.csv", "amount_usd"), ("accounts.csv", "prior_chargebacks"),
     ("chargebacks.csv", "loss_amount_usd")],
)
def test_missing_required_column_stops_the_run(data_dir, capsys, file_name, column):
    path = data_dir / file_name
    pd.read_csv(path).drop(columns=column).to_csv(path, index=False)
    with pytest.raises(ValueError, match=column):
        run_main(capsys)


@pytest.mark.parametrize("file_name", ["accounts.csv", "transactions.csv", "chargebacks.csv"])
def test_duplicate_rows_stop_the_run(data_dir, capsys, file_name):
    path = data_dir / file_name
    frame = pd.read_csv(path)
    pd.concat([frame, frame.head(1)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        run_main(capsys)


def test_missing_input_file_fails_loudly(data_dir, capsys):
    (data_dir / "chargebacks.csv").unlink()
    with pytest.raises(FileNotFoundError):
        run_main(capsys)


def test_no_chargebacks_yet(data_dir, capsys):
    path = data_dir / "chargebacks.csv"
    pd.read_csv(path).head(0).to_csv(path, index=False)
    out = run_main(capsys).out
    assert "Fraud caught:   0 transactions, $0.00" in out
    assert "Share of fraud loss caught: 0%" in out


def test_no_transactions(data_dir, capsys):
    for name in ["transactions.csv", "chargebacks.csv"]:
        path = data_dir / name
        pd.read_csv(path).head(0).to_csv(path, index=False)
    out = run_main(capsys).out
    assert "Transactions flagged for review: 0" in out
    accounts, transactions, chargebacks = analyze_fraud.load_inputs()
    scored = analyze_fraud.score_transactions(transactions, accounts)
    summary = analyze_fraud.summarize_results(scored, chargebacks)
    assert summary["risk_label"].tolist() == config.RISK_LABEL_ORDER
    assert summary["transactions"].sum() == 0


def test_numeric_columns_read_as_text_are_still_scored(data_dir, capsys):
    # e.g. an export that quotes numbers or leaves a stray space
    path = data_dir / "transactions.csv"
    tx = pd.read_csv(path, dtype=str)
    tx["device_risk_score"] = " " + tx["device_risk_score"] + " "
    tx.to_csv(path, index=False)
    accounts, transactions, _ = analyze_fraud.load_inputs()
    scored = analyze_fraud.score_transactions(transactions, accounts)
    assert scored.set_index("transaction_id").loc[50003, "risk_label"] == "high"
    assert not scored["risk_reasons"].str.contains("missing_device").any()
