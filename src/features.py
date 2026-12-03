from __future__ import annotations

import logging

import pandas as pd

import config
from fraud_logging import log_event

logger = logging.getLogger(__name__)


def build_model_frame(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    # many_to_one: a duplicated account_id would otherwise duplicate transactions
    # and double-count dollars, so pandas raises MergeError instead.
    df = transactions.merge(
        accounts, on="account_id", how="left", validate="many_to_one", indicator=True
    )

    unknown = df.loc[df["_merge"] == "left_only"]
    if not unknown.empty:
        log_event(
            logger,
            logging.WARNING,
            "unknown_accounts",
            transactions=len(unknown),
            account_ids=sorted(unknown["account_id"].unique().tolist()),
            action="account fields left blank; scored as missing data",
        )
    df = df.drop(columns="_merge")

    df["is_large_amount"] = (df["amount_usd"] >= config.LARGE_AMOUNT_USD).astype(int)
    df["login_pressure"] = pd.cut(
        df["failed_logins_24h"],
        bins=config.LOGIN_PRESSURE_BINS,
        labels=config.LOGIN_PRESSURE_LABELS,
        right=False,
    )

    return df
