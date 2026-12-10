import pandas as pd

def validate_frame(frame):
    errors = []
    if "multiplier" not in frame.columns:
        return ["Missing required column: multiplier"]
    values = pd.to_numeric(frame["multiplier"], errors="coerce")
    if values.isna().any():
        errors.append("Multiplier contains missing or non-numeric values")
    if (values <= 0).any():
        errors.append("Multipliers must be greater than zero")
    if "round_id" in frame and frame["round_id"].duplicated().any():
        errors.append("Duplicate round_id values found")
    if "timestamp_utc" in frame:
        parsed = pd.to_datetime(frame["timestamp_utc"], utc=True, errors="coerce")
        if parsed.isna().any():
            errors.append("Some timestamp_utc values are invalid")
    return errors
