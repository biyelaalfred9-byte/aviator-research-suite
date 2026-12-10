"""Download and normalize the public DATA-001 research corpus.

The two upstream sources have different levels of metadata. This script keeps
them identifiable and does not invent timestamps for the multiplier-only file.
It writes a local CSV; it does not commit or redistribute the data.
"""
from pathlib import Path
import pandas as pd

SOURCES = {
    "multipliers_only": "https://raw.githubusercontent.com/hddvision/research-data/master/datasets/DATA-001/multipliers.csv",
    "timestamped_rounds": "https://raw.githubusercontent.com/hddvision/research-data/master/datasets/DATA-001/aviator_dataset-1.csv",
}


def main():
    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 732k multipliers; source does not provide timestamps or round IDs.
    raw_a = pd.read_csv(SOURCES["multipliers_only"])
    if "Multiplier" not in raw_a.columns:
        raise ValueError("Unexpected columns in multipliers-only source")
    a = pd.DataFrame({
        "round_id": [f"multiplier_only_{i:07d}" for i in range(1, len(raw_a) + 1)],
        "multiplier": pd.to_numeric(raw_a["Multiplier"], errors="coerce"),
        "timestamp_utc": pd.NaT,
        "source": "hddvision_DATA-001/multipliers.csv (upstream: Waqas56jb)",
        "source_row": range(1, len(raw_a) + 1),
        "timestamp_duplicate": False,
        "sequence_order_verified": False,
    })

    # 33k timestamped records; preserve duplicate timestamps and flag them.
    raw_b = pd.read_csv(SOURCES["timestamped_rounds"])
    required = {"timestamp", "crash_multiplier"}
    if not required.issubset(raw_b.columns):
        raise ValueError(f"Unexpected columns in timestamped source: {list(raw_b.columns)}")
    timestamps = pd.to_datetime(raw_b["timestamp"], utc=True, errors="coerce")
    duplicate = timestamps.duplicated(keep=False)
    b = pd.DataFrame({
        "round_id": [f"timestamped_{i:06d}" for i in range(1, len(raw_b) + 1)],
        "multiplier": pd.to_numeric(raw_b["crash_multiplier"], errors="coerce"),
        "timestamp_utc": timestamps,
        "source": "hddvision_DATA-001/aviator_dataset-1.csv (upstream: HananAIBuilds)",
        "source_row": range(1, len(raw_b) + 1),
        "timestamp_duplicate": duplicate,
        "sequence_order_verified": True,
    })

    combined = pd.concat([a, b], ignore_index=True)
    bad = combined["multiplier"].isna() | (combined["multiplier"] < 1)
    if bad.any():
        raise ValueError(f"Found {int(bad.sum())} invalid multiplier rows; refusing partial import")
    combined.to_csv(output_dir / "aviator_public_research.csv", index=False)
    print(f"Imported {len(combined):,} rows to data/aviator_public_research.csv")
    print(f"  Multiplier-only, no timestamps: {len(a):,}")
    print(f"  Timestamped: {len(b):,}")
    print(f"  Duplicate timestamp rows flagged: {int(duplicate.sum()):,}")
    print("Note: dataset provenance and upstream reuse terms remain subject to review.")


if __name__ == "__main__":
    main()
