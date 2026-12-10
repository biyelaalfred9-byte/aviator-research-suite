import pandas as pd

def summarize(frame):
    if frame.empty or "multiplier" not in frame:
        return {"count": 0}
    x = pd.to_numeric(frame["multiplier"], errors="coerce").dropna()
    return {
        "count": int(x.size),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "min": float(x.min()),
        "max": float(x.max()),
        "std": float(x.std()) if x.size > 1 else 0.0,
        "threshold_rates": {str(t): float((x >= t).mean()) for t in (1.5, 2, 5, 10)},
        "longest_below_2_streak": longest_streak(x < 2),
    }

def longest_streak(condition):
    best = current = 0
    for value in condition:
        current = current + 1 if bool(value) else 0
        best = max(best, current)
    return best
