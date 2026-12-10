# Aviator Research Suite

A clean-room, research-only toolkit for analysing **authorized** historical crash-game results. It does not connect to betting accounts, scrape BetPawa, place bets, cash out, or predict the next multiplier.

## Features
- CSV import with timestamp, multiplier and duplicate-round validation
- SQLite storage for a shared research dataset
- Descriptive distributions, threshold frequencies and streak analysis
- Chronological ML audit with shuffled-label baseline (diagnostic only)
- Probability benchmark: Bayesian Beta-Binomial, Markov transition, logistic regression, random forest, ExtraTrees and histogram gradient boosting
- Calibration checks using Brier score, log loss, AUC and expected calibration error
- Pattern specialists: streaks, transition matrices, rolling regimes, autocorrelation, distribution drift and permutation-based dependence tests
- Fairness/data-quality readiness checks
- Coordinated specialist agents and Streamlit dashboard
- GitHub Actions tests and research artifacts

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


## Probability research
Run the advanced chronological benchmark against an authorized, ordered CSV:

```bash
python -m src.probability_engines data/your_ordered_rounds.csv
```

The module API is currently the supported interface:

```python
import pandas as pd
from src.probability_engines import evaluate_probability_engines

frame = pd.read_csv("data/your_ordered_rounds.csv")
report = evaluate_probability_engines(frame, thresholds=(2, 3, 5, 10))
```

Every feature for round *t* is built from rounds strictly before *t*. The benchmark compares each model with a constant-rate baseline on a chronological holdout. A candidate must improve Brier score, log loss and calibration error, and exceed AUC 0.52; it is still not promoted until replicated on a later independent period. Next-round probabilities are deliberately withheld before that validation.

## Research limitations
- Crash-game multipliers may be generated independently by a cryptographic RNG. Historical streaks do not make an outcome due.
- A model can fit noise. A high in-sample score is not evidence of a future edge.
- Never merge data from different operators or games as if they were one sequence.
- Do not treat untimestamped observations as chronological.
- The public 300k Kaggle file does not identify its source platform per row, so it cannot establish BetPower-specific behavior.
- This project is not a betting recommendation or a guaranteed-profit system.


## Provably-fair verification (documented hash steps)

The game help screenshots supplied for this research describe:
- A pre-round SHA-256 commitment of the server seed.
- A completed-round SHA-512 digest formed from the server seed followed by the three participating client seeds, in that order.

The verifier checks those two claims independently. It does not connect to the betting site or collect seeds automatically.

Create a JSON file with the full, unmodified values:

```json
{
  "round_id": "example-round",
  "server_seed": "full revealed server seed",
  "client_seed_1": "full first client seed",
  "client_seed_2": "full second client seed",
  "client_seed_3": "full third client seed",
  "expected_server_seed_sha256": "64-character pre-round commitment",
  "expected_combined_sha512": "128-character completed-round hash",
  "displayed_multiplier": 2.17
}
```

Run:

```bash
python -m src.provably_fair data/round.json --output data/round_verification.json
```

A successful report means both documented hash checks match. It does **not** establish that the multiplier was independently reproduced: the supplied help text does not specify the exact SHA-512-to-multiplier conversion formula. Do not treat a verified past round as a prediction of a future round.
