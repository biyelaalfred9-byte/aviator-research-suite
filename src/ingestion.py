import pandas as pd
from .validation import validate_frame

def load_csv(path):
    frame = pd.read_csv(path)
    errors = validate_frame(frame)
    if errors:
        raise ValueError("; ".join(errors))
    frame["multiplier"] = pd.to_numeric(frame["multiplier"])
    return frame
