import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

def chronological_baseline_audit(frame):
    """Leakage-aware diagnostic only; never a next-round prediction service."""
    if len(frame) < 30 or "multiplier" not in frame:
        return {"status": "insufficient_data"}
    x = np.arange(len(frame)).reshape(-1, 1)
    y = (frame["multiplier"].astype(float).to_numpy() >= 2).astype(int)
    cut = int(len(y) * 0.8)
    model = DummyClassifier(strategy="most_frequent").fit(x[:cut], y[:cut])
    score = accuracy_score(y[cut:], model.predict(x[cut:]))
    shuffled = np.random.default_rng(7).permutation(y)
    shuffled_model = DummyClassifier(strategy="most_frequent").fit(x[:cut], shuffled[:cut])
    shuffled_score = accuracy_score(shuffled[cut:], shuffled_model.predict(x[cut:]))
    return {"status": "diagnostic_only", "holdout_majority_accuracy": float(score),
            "shuffled_label_accuracy": float(shuffled_score),
            "warning": "Past outcomes do not establish predictive power or future edge."}
