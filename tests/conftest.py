"""Shared fixtures for the fraud scoring test suite."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import analyze_fraud

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_DIR = REPO_ROOT / "data"


@pytest.fixture
def real_inputs():
    """(accounts, transactions, chargebacks) loaded from the checked-in CSVs."""
    return analyze_fraud.load_inputs()


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """A writable copy of data/ that analyze_fraud reads from for this test.

    Tests can edit the CSVs here to simulate bad or unusual input files
    without touching the real data.
    """
    target = tmp_path / "data"
    shutil.copytree(REAL_DATA_DIR, target)
    monkeypatch.setattr(analyze_fraud, "DATA_DIR", target)
    return target
