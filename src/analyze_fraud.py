from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import pandas as pd

import config
from features import build_model_frame
from fraud_logging import configure_logging, log_event
from risk_rules import explain_transaction, label_risk


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "accounts": ["account_id", "prior_chargebacks"],
    "transactions": [
        "transaction_id",
        "account_id",
        "amount_usd",
        "device_risk_score",
        "is_international",
        "velocity_24h",
        "failed_logins_24h",
    ],
    "chargebacks": ["transaction_id", "loss_amount_usd"],
}

UNIQUE_KEYS = {
    "accounts": "account_id",
    "transactions": "transaction_id",
    "chargebacks": "transaction_id",
}


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    log_event(
        logger,
        logging.INFO,
        "inputs_loaded",
        accounts=len(accounts),
        transactions=len(transactions),
        chargebacks=len(chargebacks),
    )
    return accounts, transactions, chargebacks


def validate_inputs(
    accounts: pd.DataFrame, transactions: pd.DataFrame, chargebacks: pd.DataFrame
) -> None:
    """Stop the run on structural data problems; warn on recoverable ones."""
    tables = {"accounts": accounts, "transactions": transactions, "chargebacks": chargebacks}

    for name, frame in tables.items():
        missing = [col for col in REQUIRED_COLUMNS[name] if col not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")

        key = UNIQUE_KEYS[name]
        duplicated = frame.loc[frame[key].duplicated(), key]
        if not duplicated.empty:
            raise ValueError(
                f"{name} has duplicate {key} values (would double-count totals): "
                f"{sorted(duplicated.unique().tolist())[:10]}"
            )

    orphans = chargebacks.loc[~chargebacks["transaction_id"].isin(transactions["transaction_id"])]
    if not orphans.empty:
        log_event(
            logger,
            logging.WARNING,
            "chargebacks_without_transaction",
            chargebacks=len(orphans),
            loss_amount_usd=round(float(orphans["loss_amount_usd"].sum()), 2),
            transaction_ids=orphans["transaction_id"].tolist()[:10],
        )

    missing_loss = int(chargebacks["loss_amount_usd"].isna().sum())
    if missing_loss:
        log_event(logger, logging.WARNING, "chargebacks_missing_loss_amount", chargebacks=missing_loss)


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)

    results = [explain_transaction(tx) for tx in model_frame.to_dict("records")]
    model_frame["risk_score"] = [score for score, _ in results]
    model_frame["risk_reasons"] = [";".join(reasons) for _, reasons in results]
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)

    rule_hits: Counter = Counter()
    for (tx_id, label), (score, reasons) in zip(
        model_frame[["transaction_id", "risk_label"]].itertuples(index=False), results
    ):
        rule_hits.update(reasons)
        log_event(
            logger,
            logging.DEBUG,
            "transaction_scored",
            transaction_id=tx_id,
            risk_score=score,
            risk_label=label,
            reasons=reasons,
        )
        if label == "high":
            log_event(
                logger,
                logging.INFO,
                "high_risk_flagged",
                transaction_id=tx_id,
                risk_score=score,
                reasons=reasons,
            )

    missing_hits = {r: n for r, n in rule_hits.items() if r.startswith("missing_")}
    if missing_hits:
        log_event(
            logger,
            logging.WARNING,
            "missing_values_scored_conservatively",
            points_per_missing_field=config.MISSING_VALUE_POINTS,
            counts=missing_hits,
        )

    log_event(
        logger,
        logging.INFO,
        "scoring_complete",
        rules_version=config.RULES_VERSION,
        transactions=len(model_frame),
        label_counts={
            label: int((model_frame["risk_label"] == label).sum())
            for label in config.RISK_LABEL_ORDER
        },
        rule_hits=dict(sorted(rule_hits.items())),
    )
    return model_frame


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    known_fraud = scored.merge(
        chargebacks[["transaction_id", "loss_amount_usd"]],
        on="transaction_id",
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    known_fraud["is_chargeback"] = (known_fraud["_merge"] == "both").astype(int)
    known_fraud["fraud_loss_usd"] = known_fraud["loss_amount_usd"].fillna(0.0)

    summary = known_fraud.groupby("risk_label").agg(
        transactions=("transaction_id", "count"),
        total_amount_usd=("amount_usd", "sum"),
        avg_amount_usd=("amount_usd", "mean"),
        chargebacks=("is_chargeback", "sum"),
        fraud_loss_usd=("fraud_loss_usd", "sum"),
    )

    # Always show every label, in severity order, even when a label is empty.
    summary = summary.reindex(config.RISK_LABEL_ORDER).fillna(0)
    summary.index.name = "risk_label"
    summary["transactions"] = summary["transactions"].astype(int)
    summary["chargebacks"] = summary["chargebacks"].astype(int)

    has_rows = summary["transactions"] > 0
    summary["chargeback_rate"] = 0.0
    summary.loc[has_rows, "chargeback_rate"] = (
        summary.loc[has_rows, "chargebacks"] / summary.loc[has_rows, "transactions"]
    )
    summary["legit_transactions"] = summary["transactions"] - summary["chargebacks"]

    total_loss = summary["fraud_loss_usd"].sum()
    summary["share_of_fraud_loss"] = summary["fraud_loss_usd"] / total_loss if total_loss else 0.0

    columns = [
        "transactions",
        "total_amount_usd",
        "avg_amount_usd",
        "chargebacks",
        "chargeback_rate",
        "legit_transactions",
        "fraud_loss_usd",
        "share_of_fraud_loss",
    ]
    return summary[columns].reset_index()


def summarize_alerts(summary: pd.DataFrame) -> dict:
    """Headline numbers for the business: fraud caught vs missed, false positives."""
    is_flagged = summary["risk_label"].isin(config.FLAGGED_LABELS)
    flagged = summary.loc[is_flagged]
    missed = summary.loc[~is_flagged]
    total_loss = float(summary["fraud_loss_usd"].sum())
    caught_loss = float(flagged["fraud_loss_usd"].sum())
    return {
        "flagged_transactions": int(flagged["transactions"].sum()),
        "fraud_caught": int(flagged["chargebacks"].sum()),
        "fraud_missed": int(missed["chargebacks"].sum()),
        "false_positives": int(flagged["legit_transactions"].sum()),
        "fraud_loss_caught_usd": round(caught_loss, 2),
        "fraud_loss_missed_usd": round(total_loss - caught_loss, 2),
        "share_of_fraud_loss_caught": round(caught_loss / total_loss, 4) if total_loss else 0.0,
    }


def main() -> None:
    configure_logging()
    accounts, transactions, chargebacks = load_inputs()
    validate_inputs(accounts, transactions, chargebacks)
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
                "risk_reasons",
            ]
        ]
        # transaction_id as last key makes ties come out the same on every run
        .sort_values(
            ["risk_score", "amount_usd", "transaction_id"], ascending=[False, False, True]
        )
        .head(10)
        .to_string(index=False)
    )

    summary = summarize_results(scored, chargebacks)
    print("\nRisk summary\n")
    print(summary.to_string(index=False))

    alerts = summarize_alerts(summary)
    log_event(logger, logging.INFO, "alert_summary", flagged_labels=config.FLAGGED_LABELS, **alerts)
    print(f"\nAlert performance (flagged = {', '.join(config.FLAGGED_LABELS)})\n")
    print(f"  Transactions flagged for review: {alerts['flagged_transactions']}")
    print(f"  Fraud caught:   {alerts['fraud_caught']} transactions, ${alerts['fraud_loss_caught_usd']:,.2f}")
    print(f"  Fraud missed:   {alerts['fraud_missed']} transactions, ${alerts['fraud_loss_missed_usd']:,.2f}")
    print(f"  Share of fraud loss caught: {alerts['share_of_fraud_loss_caught']:.0%}")
    print(f"  False positives (legit transactions flagged): {alerts['false_positives']}")


if __name__ == "__main__":
    main()
