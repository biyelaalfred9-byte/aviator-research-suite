"""Build a provenance-preserving SQLite database from the two imported corpora."""
from pathlib import Path
import sqlite3
import pandas as pd

def main():
    public_path = Path("data/aviator_public_research.csv")
    kaggle_path = Path("data/aviator_kaggle_300k.csv")
    if not public_path.exists() or not kaggle_path.exists():
        raise FileNotFoundError("Both imported CSV datasets are required")
    public = pd.read_csv(public_path)
    kaggle = pd.read_csv(kaggle_path)
    public["dataset_group"] = "public_765k"
    kaggle["dataset_group"] = "kaggle_300k"
    combined = pd.concat([public, kaggle], ignore_index=True, sort=False)
    db_path = "data/aviator_research.db"
    with sqlite3.connect(db_path) as conn:
        public.to_sql("public_765k", conn, if_exists="replace", index=False)
        kaggle.to_sql("kaggle_300k", conn, if_exists="replace", index=False)
        combined.to_sql("all_rounds", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_all_timestamp ON all_rounds(timestamp_utc)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_all_source ON all_rounds(source)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_all_multiplier ON all_rounds(multiplier)")
        conn.execute("CREATE TABLE IF NOT EXISTS import_manifest (dataset_group TEXT PRIMARY KEY, rows INTEGER, source TEXT)")
        conn.execute("INSERT OR REPLACE INTO import_manifest VALUES (?, ?, ?)", ("public_765k", len(public), "hddvision/research-data DATA-001"))
        conn.execute("INSERT OR REPLACE INTO import_manifest VALUES (?, ?, ?)", ("kaggle_300k", len(kaggle), "Kaggle waruingugi/aviator"))
    print(f"SQLite database created: {db_path}")
    print(f"Public corpus: {len(public):,}")
    print(f"Kaggle corpus: {len(kaggle):,}")
    print(f"Combined rows: {len(combined):,}")
    print("Separate source tables preserve provenance; all_rounds is a union, not a claim of one game/operator.")

if __name__ == "__main__":
    main()
