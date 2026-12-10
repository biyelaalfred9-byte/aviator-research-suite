import sqlite3
import pandas as pd

def save_frame(frame, db_path="data/aviator.db"):
    with sqlite3.connect(db_path) as conn:
        frame.to_sql("rounds", conn, if_exists="append", index=False)

def read_frame(db_path="data/aviator.db"):
    with sqlite3.connect(db_path) as conn:
        try:
            return pd.read_sql_query("SELECT * FROM rounds", conn)
        except Exception:
            return pd.DataFrame()
