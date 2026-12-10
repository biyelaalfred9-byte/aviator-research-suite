# Aviator Research Suite

A clean-room, research-only toolkit for analysing **authorized** historical crash-game results. It does not connect to betting accounts, scrape BetPawa, place bets, cash out, or predict the next multiplier.

## Features
- CSV import with timestamp, multiplier and duplicate-round validation
- SQLite storage for a shared research dataset
- Descriptive distributions, threshold frequencies and streak analysis
- Chronological ML audit with shuffled-label baseline (diagnostic only)
- Fairness/data-quality readiness checks
- Seven specialist agents coordinated over the same dataset
- Streamlit dashboard and GitHub Actions tests

## Quick start
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Import a CSV with a required `multiplier` column. Recommended columns: `round_id,multiplier,timestamp_utc,source,room_id`.

## Data permissions
Only import data you are authorized to collect and use. Do not automate access to BetPawa or bypass access controls. Obtain written permission and use an approved export/API if available. Check upstream project licences before reusing their code; this repository is an independent implementation.

## Agents
Data, Validation, Statistics, Fairness, ML Audit, Research and Coordinator agents provide descriptive/diagnostic reports. They do not provide betting signals or guaranteed-profit claims.

## Tests
```bash
pytest -q
```
