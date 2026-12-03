# NimbusPay Fraud Detection Assignment

NimbusPay is a digital payments company. Fraud losses increased during the last quarter, and the fraud operations team believes some of the Python code used to score and summarize risk is flawed.

## Quick start

```bash
pip install -r requirements.txt
python src/analyze_fraud.py
pytest
```

## Configuration

All scoring thresholds, point values and risk-label cut-offs live in `src/config.py`.
Change numbers there (and bump `RULES_VERSION`) rather than editing the scoring code.

## Logs

`python src/analyze_fraud.py` prints the business report to stdout and structured
JSON log events to stderr (inputs loaded, validation warnings, unknown accounts,
missing data, each high-risk flag, rule hit counts, alert performance).
Set `FRAUD_LOG_LEVEL=DEBUG` to also log every scored transaction with its reasons.
