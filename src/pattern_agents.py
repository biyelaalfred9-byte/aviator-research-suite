"""Specialist pattern agents. All findings are descriptive, not betting signals."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _values(frame):
    if "multiplier" not in frame:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame["multiplier"], errors="coerce").dropna().astype(float)


def streak_agent(frame, threshold=2.0):
    x = _values(frame)
    if x.empty:
        return {"status": "insufficient_data"}
    below = x.lt(threshold).to_numpy()
    runs, current = [], 0
    for flag in below:
        if flag:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return {
        "threshold": threshold,
        "current_below_threshold_streak": int(current),
        "longest_below_threshold_streak": int(max(runs, default=0)),
        "streak_count": len(runs),
        "warning": "A streak does not make the next outcome due or predictable.",
    }


def transition_agent(frame, threshold=2.0):
    x = _values(frame)
    if len(x) < 3:
        return {"status": "insufficient_data"}
    state = (x.to_numpy() >= threshold).astype(int)
    counts = np.zeros((2, 2), dtype=int)
    for a, b in zip(state[:-1], state[1:]):
        counts[a, b] += 1
    # Laplace-smoothed descriptive conditional frequencies.
    probs = (counts + 1) / (counts.sum(axis=1, keepdims=True) + 2)
    return {
        "threshold": threshold,
        "state_labels": {"0": f"below_{threshold}x", "1": f"at_or_above_{threshold}x"},
        "transition_counts": counts.tolist(),
        "smoothed_transition_rates": probs.tolist(),
        "warning": "Observed transitions are descriptive; independence may still hold.",
    }


def rolling_regime_agent(frame, threshold=2.0, window=100):
    x = _values(frame)
    if len(x) < window * 2:
        return {"status": "insufficient_data", "required_rows": window * 2}
    hit = x.ge(threshold).astype(float)
    recent = float(hit.tail(window).mean())
    previous = float(hit.iloc[-2 * window:-window].mean())
    return {
        "threshold": threshold,
        "window": window,
        "recent_hit_rate": recent,
        "previous_window_hit_rate": previous,
        "difference": recent - previous,
        "status": "distribution_shift_flag" if abs(recent - previous) >= 0.10 else "no_large_shift_detected",
        "warning": "A detected historical shift is not evidence it will persist.",
    }


def dependence_agent(frame, max_lag=20):
    x = _values(frame)
    if len(x) < 200:
        return {"status": "insufficient_data"}
    # Winsorize only for stable diagnostic correlations; retain original data elsewhere.
    z = np.log1p(x.to_numpy())
    lo, hi = np.quantile(z, [0.01, 0.99])
    z = np.clip(z, lo, hi)
    acf = {}
    for lag in range(1, max_lag + 1):
        a, b = z[:-lag], z[lag:]
        acf[str(lag)] = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else 0.0
    peak = max(acf, key=lambda k: abs(acf[k]))
    return {
        "method": "log1p multipliers, winsorized at 1st/99th percentiles",
        "autocorrelation_by_lag": acf,
        "largest_absolute_lag": int(peak),
        "largest_absolute_correlation": acf[peak],
        "warning": "Small sample correlations can occur by chance; test on later data.",
    }


def distribution_drift_agent(frame, window=500):
    x = _values(frame)
    if len(x) < window * 2:
        return {"status": "insufficient_data", "required_rows": window * 2}
    old = np.log1p(x.iloc[-2 * window:-window].to_numpy())
    new = np.log1p(x.iloc[-window:].to_numpy())
    old_q = np.quantile(old, [0.1, 0.5, 0.9]).tolist()
    new_q = np.quantile(new, [0.1, 0.5, 0.9]).tolist()
    old_rate = float((x.iloc[-2 * window:-window] >= 2).mean())
    new_rate = float((x.iloc[-window:] >= 2).mean())
    return {
        "window": window,
        "previous_log_quantiles_10_50_90": old_q,
        "recent_log_quantiles_10_50_90": new_q,
        "previous_2x_rate": old_rate,
        "recent_2x_rate": new_rate,
        "absolute_2x_rate_change": abs(new_rate - old_rate),
        "warning": "Distribution drift describes past windows and may be random noise.",
    }



def permutation_dependence_agent(frame, threshold=2.0, permutations=399, seed=29):
    """Permutation test for lag-1 dependence; capped to keep runtime predictable."""
    x = _values(frame)
    if len(x) < 500:
        return {"status": "insufficient_data"}
    x = x.tail(10000).to_numpy()
    binary = (x >= threshold).astype(float)
    observed = float(np.corrcoef(binary[:-1], binary[1:])[0, 1])
    if not np.isfinite(observed):
        return {"status": "constant_sequence"}
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        shuffled = rng.permutation(binary)
        value = np.corrcoef(shuffled[:-1], shuffled[1:])[0, 1]
        if np.isfinite(value):
            null.append(float(value))
    p_value = (1 + sum(abs(v) >= abs(observed) for v in null)) / (1 + len(null))
    return {
        "threshold": threshold,
        "sample_rows": int(len(binary)),
        "permutations": int(len(null)),
        "observed_lag1_binary_correlation": observed,
        "two_sided_permutation_p_value": float(p_value),
        "status": "dependence_candidate_for_replication" if p_value < 0.01 else "no_strong_dependence_detected",
        "warning": "A small p-value is exploratory, not proof of predictability; replicate on later data.",
    }


def run_pattern_agents(frame):
    return {
        "streak_pattern_agent": streak_agent(frame),
        "transition_pattern_agent": transition_agent(frame),
        "rolling_regime_agent": rolling_regime_agent(frame),
        "dependence_pattern_agent": dependence_agent(frame),
        "distribution_drift_agent": distribution_drift_agent(frame),
        "permutation_dependence_agent": permutation_dependence_agent(frame),
    }
