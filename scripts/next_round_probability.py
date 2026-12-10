#!/usr/bin/env python3
"""Research-only next-round threshold probability benchmark.

This estimates probabilities from past outcomes; it does not reveal or predict a
cryptographic RNG seed. It uses a chronological holdout and refuses to label a
model useful unless it beats a simple historical-rate baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_features(multiplier: pd.Series) -> pd.DataFrame:
    values = multiplier.astype(float).reset_index(drop=True)
    log_values = np.log1p(values)
    features = pd.DataFrame(index=values.index)

    for lag in range(1, 6):
        features[f"lag_log_{lag}"] = log_values.shift(lag)

    prior_log = log_values.shift(1)
    prior_values = values.shift(1)
    for window in (5, 10, 20, 50, 100):
        features[f"mean_log_{window}"] = prior_log.rolling(window).mean()
        features[f"std_log_{window}"] = prior_log.rolling(window).std()
        for threshold in (2, 5, 10):
            features[f"rate_ge_{threshold}_{window}"] = (
                prior_values.ge(threshold).rolling(window).mean()
            )
        features[f"below_2_count_{window}"] = (
            prior_values.lt(2).rolling(window).sum()
        )

    return features.replace([np.inf, -np.inf], np.nan)


def load_rounds(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "multiplier" not in frame.columns:
        raise ValueError("CSV must contain a multiplier column.")

    frame["multiplier"] = pd.to_numeric(frame["multiplier"], errors="coerce")
    frame = frame.dropna(subset=["multiplier"])
    frame = frame[frame["multiplier"] >= 1.0].copy()

    if "timestamp_utc" in frame.columns:
        frame["timestamp_utc"] = pd.to_datetime(
            frame["timestamp_utc"], utc=True, errors="coerce"
        )
        if frame["timestamp_utc"].notna().all():
            order_cols = ["timestamp_utc"]
            if "source_row" in frame.columns:
                order_cols.append("source_row")
            frame = frame.sort_values(order_cols, kind="stable")
        else:
            raise ValueError(
                "Timestamp column is incomplete. Supply a fully ordered sequence; "
                "do not silently mix timestamped and untimestamped rounds."
            )
    elif "sequence_order" in frame.columns:
        frame = frame.sort_values("sequence_order", kind="stable")
    else:
        raise ValueError(
            "Need timestamp_utc or sequence_order to establish chronological order."
        )

    if "sequence_order_verified" in frame.columns:
        verified = pd.to_numeric(
            frame["sequence_order_verified"], errors="coerce"
        ).fillna(0)
        if not verified.eq(1).all():
            raise ValueError("Sequence order is not verified for every row.")

    return frame.reset_index(drop=True)


def evaluate_target(features: pd.DataFrame, values: pd.Series, threshold: float,
                    train_end: int) -> dict:
    y = (values.to_numpy() >= threshold).astype(int)
    test_start = train_end
    if len(np.unique(y[:train_end])) < 2 or len(np.unique(y[test_start:])) < 2:
        return {"threshold": threshold, "status": "INSUFFICIENT_CLASS_VARIATION"}

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(features.iloc[:train_end], y[:train_end])
    probabilities = model.predict_proba(features.iloc[test_start:])[:, 1]
    baseline_rate = float(y[:train_end].mean())
    baseline = np.full(len(probabilities), baseline_rate)

    auc = float(roc_auc_score(y[test_start:], probabilities))
    model_loss = float(log_loss(y[test_start:], probabilities, labels=[0, 1]))
    baseline_loss = float(log_loss(y[test_start:], baseline, labels=[0, 1]))
    model_brier = float(brier_score_loss(y[test_start:], probabilities))
    baseline_brier = float(brier_score_loss(y[test_start:], baseline))

    # Conservative gate: modestly above chance and a material log-loss gain.
    improvement = (baseline_loss - model_loss) / baseline_loss if baseline_loss else 0.0
    has_edge = auc >= 0.52 and improvement >= 0.01
    return {
        "threshold": threshold,
        "status": "RESEARCH_EDGE_CANDIDATE" if has_edge else "NO_RELIABLE_EDGE",
        "train_rows": int(train_end),
        "test_rows": int(len(y) - test_start),
        "train_base_rate": baseline_rate,
        "test_actual_rate": float(y[test_start:].mean()),
        "model_auc": auc,
        "baseline_auc": 0.5,
        "model_log_loss": model_loss,
        "baseline_log_loss": baseline_loss,
        "relative_log_loss_improvement": improvement,
        "model_brier": model_brier,
        "baseline_brier": baseline_brier,
        "next_round_probability_estimate": None,
        "note": "Diagnostic probability only; not evidence of RNG predictability.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Ordered CSV containing multiplier and timestamp_utc")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[2, 5, 10])
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--output", default="next_round_probability_report.json")
    args = parser.parse_args()

    if not 0.5 <= args.train_fraction <= 0.9:
        raise ValueError("--train-fraction must be between 0.5 and 0.9.")

    frame = load_rounds(args.csv)
    if len(frame) < 1000:
        raise ValueError("At least 1,000 ordered rounds are required.")

    features = make_features(frame["multiplier"])
    train_end = int(len(frame) * args.train_fraction)
    results = [
        evaluate_target(features, frame["multiplier"], threshold, train_end)
        for threshold in args.thresholds
    ]

    # Fit each model on all available history only to produce a probability
    # estimate for the next unseen round. This is explicitly withheld unless
    # the chronological holdout passes the edge gate.
    for result in results:
        if result["status"] != "RESEARCH_EDGE_CANDIDATE":
            continue
        threshold = result["threshold"]
        y = (frame["multiplier"].to_numpy() >= threshold).astype(int)
        if len(np.unique(y)) < 2:
            result["status"] = "INSUFFICIENT_CLASS_VARIATION"
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        )
        model.fit(features, y)
        result["next_round_probability_estimate"] = float(
            model.predict_proba(features.iloc[[-1]])[0, 1]
        )

    report = {
        "dataset": str(Path(args.csv)),
        "rounds_used": int(len(frame)),
        "time_start": str(frame["timestamp_utc"].min()) if "timestamp_utc" in frame else None,
        "time_end": str(frame["timestamp_utc"].max()) if "timestamp_utc" in frame else None,
        "train_fraction": args.train_fraction,
        "method": "past-only rolling features; chronological holdout; logistic regression",
        "results": results,
        "warning": (
            "Historical crash outcomes cannot reveal a properly implemented "
            "cryptographic RNG's next result. Dataset mixing or missing operator "
            "labels can invalidate conclusions. Do not use as a betting signal."
        ),
    }
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
