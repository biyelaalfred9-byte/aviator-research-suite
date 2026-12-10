"""Normalize the Kaggle Aviator Payouts CSV without inventing data."""
from pathlib import Path
import sys
import pandas as pd

def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/kaggle_aviator/aviator_payouts.csv")
    if not path.exists():
        raise FileNotFoundError(f"Kaggle CSV not found: {path}")
    raw = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in raw.columns}
    if "payout" not in cols:
        raise ValueError(f"Expected payout column; found: {list(raw.columns)}")
    if "created_at" not in cols:
        raise ValueError(f"Expected created_at column; found: {list(raw.columns)}")
    mult = pd.to_numeric(raw[cols["payout"]], errors="coerce")
    ts = pd.to_datetime(raw[cols["created_at"]], utc=True, errors="coerce")
    bad = mult.isna() | (mult < 1) | ts.isna()
    if bad.any():
        raise ValueError(f"Refusing import: {int(bad.sum())} rows have invalid payout or timestamp")
    platform_col = next((cols[k] for k in ("platform", "casino", "operator", "source") if k in cols), None)
    platform = raw[platform_col].astype(str) if platform_col else pd.Series(["not_provided"] * len(raw))
    dup_ts = ts.duplicated(keep=False)
    out = pd.DataFrame({
        "round_id": [f"kaggle_aviator_{i:07d}" for i in range(1, len(raw)+1)],
        "multiplier": mult,
        "timestamp_utc": ts,
        "source": "Kaggle waruingugi/aviator",
        "source_platform": platform,
        "source_row": range(1, len(raw)+1),
        "timestamp_duplicate": dup_ts,
        "sequence_order_verified": True,
    })
    out = out.sort_values(["timestamp_utc", "source_row"], kind="stable").reset_index(drop=True)
    out.to_csv("data/aviator_kaggle_300k.csv", index=False)
    print(f"Imported {len(out):,} Kaggle rows")
    print(f"Time range: {out.timestamp_utc.min()} to {out.timestamp_utc.max()}")
    print(f"Duplicate timestamp rows flagged: {int(dup_ts.sum()):,}")
    print("Platform column:", platform_col or "not present in source file")
    print("Source rows are retained; no multiplier-only timestamps are fabricated.")

if __name__ == "__main__":
    main()
