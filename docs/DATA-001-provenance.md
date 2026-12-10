# DATA-001 public research corpus

Source index: https://github.com/hddvision/research-data

The index lists two component files:
- `multipliers.csv`: 732,367 multiplier observations, upstream attributed to https://github.com/Waqas56jb/aviator-multiplier-prediction-ml
- `aviator_dataset-1.csv`: 33,262 timestamped observations, upstream attributed to https://github.com/HananAIBuilds/aviator-ml-analysis

Observed during an initial read-only inspection:
- Combined listed rows: 765,629.
- The multiplier-only file has no timestamps or round IDs. Do not treat its row order as verified chronology.
- The timestamped file spans 2026-01-27 through 2026-02-23 and contains 85 rows sharing a timestamp with another row. The importer flags, but does not delete, those rows.
- The timestamped file has `num_bets` and `total_bet_amount` columns; most `total_bet_amount` entries are zero. These fields are not used by the importer.

## Rights and provenance caution

The index says “Research use. Respect original data source terms.” The Waqas repository displays an MIT licence, but its README attributes the dataset to Kaggle; the code licence alone does not establish the dataset's licence. The Hanan repository does not display a dataset licence. Treat the combined data as **provisional, private research input only**; do not republish, redistribute, or use commercially unless the original data rights are clarified.

Neither component is identified as BetPawa-specific. Do not mix these observations with a BetPawa dataset or claim they represent BetPawa rounds.

## Local import

Run from the repository root:

```bash
python scripts/import_public_research_dataset.py
```

This downloads the source CSVs and creates `data/aviator_public_research.csv`. The source files are not committed to this repository. Preserve source labels and the timestamp-quality flags in every analysis.
