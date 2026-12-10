"""Leakage-aware probability engines for crash-game research.

These models estimate historical conditional frequencies only. They cannot infer
a properly implemented cryptographic RNG's future state or guarantee an edge.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import beta as beta_distribution


DEFAULT_THRESHOLDS = (2.0, 5.0, 10.0)
MIN_TRAIN_ROWS = 500
MIN_TEST_ROWS = 100


def chronological_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a validated chronological copy; never guess order for untimed data."""
    if "multiplier" not in frame:
        raise ValueError("Missing required multiplier column.")
    result = frame.copy()
    result["multiplier"] = pd.to_numeric(result["multiplier"], errors="coerce")
    result = result.dropna(subset=["multiplier"])
    result = result[result["multiplier"] >= 1.0].copy()
    if "timestamp_utc" in result.columns:
        result["timestamp_utc"] = pd.to_datetime(
            result["timestamp_utc"], utc=True, errors="coerce"
        )
        if result["timestamp_utc"].isna().any():
            raise ValueError("Timestamped analysis requires complete valid timestamps.")
        keys = ["timestamp_utc"]
        if "source_row" in result.columns:
            keys.append("source_row")
        result = result.sort_values(keys, kind="stable")
    elif "sequence_order" in result.columns:
        result = result.sort_values("sequence_order", kind="stable")
    elif "sequence_order_verified" in result.columns:
        verified = pd.to_numeric(
            result["sequence_order_verified"], errors="coerce"
        ).fillna(0)
        if not verified.eq(1).all():
            raise ValueError("Sequence order is not verified.")
    else:
        raise ValueError("Need timestamp_utc or an explicit sequence_order column.")
    return result.reset_index(drop=True)


def build_past_only_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Every feature for round t uses only outcomes strictly before t."""
    x = frame["multiplier"].astype(float).reset_index(drop=True)
    log_x = np.log1p(x)
    prior = log_x.shift(1)
    prior_raw = x.shift(1)
    features = pd.DataFrame(index=x.index)

    for lag in range(1, 11):
        features[f"log_lag_{lag}"] = log_x.shift(lag)

    for window in (5, 10, 20, 50, 100, 250):
        roll = prior.rolling(window, min_periods=window)
        features[f"log_mean_{window}"] = roll.mean()
        features[f"log_std_{window}"] = roll.std()
        features[f"log_median_{window}"] = prior.rolling(
            window, min_periods=window
        ).median()
        features[f"below_2_rate_{window}"] = prior_raw.lt(2).rolling(
            window, min_periods=window
        ).mean()
        for threshold in (2, 3, 5, 10):
            features[f"rate_ge_{threshold}_{window}"] = prior_raw.ge(
                threshold
            ).rolling(window, min_periods=window).mean()

    # Current streak is computed from prior outcomes only.
    below = prior_raw.lt(2).fillna(False).to_numpy()
    above = prior_raw.ge(2).fillna(False).to_numpy()
    streak_below, streak_above = [], []
    a = b = 0
    for lo, hi in zip(below, above):
        a = a + 1 if lo else 0
        b = b + 1 if hi else 0
        streak_below.append(a)
        streak_above.append(b)
    features["prior_below_2_streak"] = streak_below
    features["prior_above_2_streak"] = streak_above

    if "timestamp_utc" in frame.columns:
        # Use the previous completed round timestamp, not the target round timestamp.
        ts = pd.to_datetime(frame["timestamp_utc"], utc=True).shift(1)
        hour = ts.dt.hour
        minute = hour * 60 + ts.dt.minute
        # Cyclic time-of-day features; optional and non-causal metadata only.
        features["time_sin"] = np.sin(2 * np.pi * minute / 1440)
        features["time_cos"] = np.cos(2 * np.pi * minute / 1440)

    return features.replace([np.inf, -np.inf], np.nan)


def _models(seed: int = 17):
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.2, max_iter=1500, class_weight=None),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=100, max_depth=5, min_samples_leaf=30,
                max_features=0.7, class_weight=None, random_state=seed,
                n_jobs=-1,
            ),
        ),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=100, max_depth=5, min_samples_leaf=30,
                max_features=0.7, class_weight=None, random_state=seed,
                n_jobs=-1,
            ),
        ),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_iter=100, max_leaf_nodes=7, learning_rate=0.04,
                l2_regularization=2.0, random_state=seed,
            ),
        ),
    }


def _safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def expected_calibration_error(y, p, bins=10):
    """Weighted absolute gap between predicted and observed bin frequencies."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = max(len(y), 1)
    error = 0.0
    for index in range(bins):
        mask = (p >= edges[index]) & (
            p <= edges[index + 1] if index == bins - 1 else p < edges[index + 1]
        )
        if mask.any():
            error += mask.sum() / total * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(error)


def evaluate_probability_engines(
    frame: pd.DataFrame,
    thresholds=DEFAULT_THRESHOLDS,
    train_fraction: float = 0.70,
) -> dict:
    """Chronological holdout benchmark plus expanding-window model comparison."""
    if not 0.5 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.5 and 0.9.")
    ordered = chronological_frame(frame)
    if len(ordered) < MIN_TRAIN_ROWS + MIN_TEST_ROWS:
        return {"status": "insufficient_data", "rows": int(len(ordered))}

    features = build_past_only_features(ordered)
    first_valid = 250
    if int(len(ordered) * train_fraction) - first_valid < MIN_TRAIN_ROWS:
        first_valid = 100
    usable = np.arange(first_valid, len(ordered))
    cut = int(len(ordered) * train_fraction)
    train_idx = usable[usable < cut]
    test_idx = usable[usable >= cut]
    if len(train_idx) < MIN_TRAIN_ROWS or len(test_idx) < MIN_TEST_ROWS:
        return {"status": "insufficient_ordered_history", "rows": int(len(ordered))}

    output = {
        "status": "completed_diagnostic",
        "rows": int(len(ordered)),
        "train_rows": int(len(train_idx)),
        "holdout_rows": int(len(test_idx)),
        "feature_count": int(features.shape[1]),
        "thresholds": {},
        "model_policy": (
            "No engine is promoted unless it beats the constant-rate baseline "
            "on both Brier score and log loss, with AUC above 0.52."
        ),
    }

    for threshold in thresholds:
        y = (ordered["multiplier"].to_numpy() >= float(threshold)).astype(int)
        y_train, y_test = y[train_idx], y[test_idx]
        key = str(float(threshold)).rstrip("0").rstrip(".")
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            output["thresholds"][key] = {"status": "insufficient_class_variation"}
            continue

        base_rate = float(y_train.mean())
        baseline_p = np.full(len(y_test), base_rate)
        baseline_brier = float(brier_score_loss(y_test, baseline_p))
        baseline_log = float(log_loss(y_test, baseline_p, labels=[0, 1]))
        baseline_ece = expected_calibration_error(y_test, baseline_p)
        candidates = {}

        # Bayesian Beta-Binomial posterior for the threshold's base rate.
        successes = int(y_train.sum())
        failures = int(len(y_train) - successes)
        alpha_post, beta_post = successes + 0.5, failures + 0.5
        bayes_p = alpha_post / (alpha_post + beta_post)
        bayes_predictions = np.full(len(y_test), bayes_p)
        candidates["bayesian_beta_binomial"] = {
            "brier": float(brier_score_loss(y_test, bayes_predictions)),
            "log_loss": float(log_loss(y_test, bayes_predictions, labels=[0, 1])),
            "ece": expected_calibration_error(y_test, bayes_predictions),
            "auc": 0.5,
            "posterior_probability": float(bayes_p),
            "credible_interval_95": [
                float(beta_distribution.ppf(0.025, alpha_post, beta_post)),
                float(beta_distribution.ppf(0.975, alpha_post, beta_post)),
            ],
            "interpretation": "Bayesian base-rate estimate, not a pattern-based edge.",
        }

        # First-order Markov transition model with Laplace smoothing.
        previous_state = np.r_[0, y[:-1]]
        transition_counts = np.ones((2, 2), dtype=float)
        for idx in train_idx:
            transition_counts[int(previous_state[idx]), int(y[idx])] += 1
        transition_prob = transition_counts[:, 1] / transition_counts.sum(axis=1)
        markov_predictions = transition_prob[previous_state[test_idx].astype(int)]
        candidates["markov_transition"] = {
            "brier": float(brier_score_loss(y_test, markov_predictions)),
            "log_loss": float(log_loss(
                y_test, np.clip(markov_predictions, 1e-6, 1 - 1e-6), labels=[0, 1]
            )),
            "ece": expected_calibration_error(y_test, markov_predictions),
            "auc": _safe_auc(y_test, markov_predictions),
            "transition_counts_laplace_smoothed": transition_counts.astype(int).tolist(),
            "conditional_probabilities": transition_prob.tolist(),
            "interpretation": "Transition baseline; not proof that rounds are dependent.",
        }

        # Bound compute on very large archives while retaining the latest
        # contiguous training window; holdout remains untouched.
        fit_idx = train_idx[-30000:]

        for name, model in _models().items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(features.iloc[fit_idx], y[fit_idx])
                    p = model.predict_proba(features.iloc[test_idx])[:, 1]
                p = np.clip(p, 1e-6, 1 - 1e-6)
                brier = float(brier_score_loss(y_test, p))
                ll = float(log_loss(y_test, p, labels=[0, 1]))
                auc = _safe_auc(y_test, p)
                candidates[name] = {
                    "brier": brier,
                    "log_loss": ll,
                    "ece": expected_calibration_error(y_test, p),
                    "auc": auc,
                    "relative_brier_improvement": (
                        (baseline_brier - brier) / baseline_brier
                        if baseline_brier else 0.0
                    ),
                    "relative_log_loss_improvement": (
                        (baseline_log - ll) / baseline_log if baseline_log else 0.0
                    ),
                }
            except (ValueError, FloatingPointError) as exc:
                candidates[name] = {"error": str(exc)}

        eligible = [
            (name, metrics) for name, metrics in candidates.items()
            if "error" not in metrics and metrics["auc"] is not None
            and metrics["auc"] >= 0.52
            and metrics["brier"] < baseline_brier
            and metrics["log_loss"] < baseline_log
            and metrics.get("ece", 1.0) <= baseline_ece
        ]
        eligible.sort(
            key=lambda item: (
                item[1]["log_loss"], item[1]["brier"], -item[1]["auc"]
            )
        )
        winner = eligible[0][0] if eligible else None
        output["thresholds"][key] = {
            "status": "candidate_requires_replication" if winner else "NO_RELIABLE_EDGE",
            "training_base_rate": base_rate,
            "model_fit_rows": int(len(fit_idx)),
            "holdout_actual_rate": float(y_test.mean()),
            "baseline": {
                "brier": baseline_brier, "log_loss": baseline_log,
                "ece": baseline_ece, "auc": 0.5
            },
            "engines": candidates,
            "best_candidate": winner,
            "next_round_probability": None,
            "probability_policy": (
                "Withheld until candidate passes independent later-period replication "
                "and calibration checks."
            ),
        }
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Chronological Aviator threshold probability benchmark"
    )
    parser.add_argument("csv", help="Authorized ordered CSV with multiplier and timestamps")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[2, 3, 5, 10])
    parser.add_argument("--output", default="probability_engine_report.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    report = evaluate_probability_engines(frame, thresholds=args.thresholds)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
