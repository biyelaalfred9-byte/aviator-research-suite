import numpy as np
import pandas as pd
import pytest

from src.probability_engines import (\n    build_past_only_features, chronological_frame, evaluate_probability_engines\n)


def sample_frame(n=400):
    rng = np.random.default_rng(4)
    return pd.DataFrame({
        "timestamp_utc": pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC"),
        "multiplier": 1 + rng.lognormal(mean=0.3, sigma=0.8, size=n),
        "source_row": np.arange(n),
    })


def test_chronological_frame_sorts_by_timestamp():
    frame = sample_frame(10).sample(frac=1, random_state=2)
    ordered = chronological_frame(frame)
    assert ordered["timestamp_utc"].is_monotonic_increasing


def test_features_use_only_prior_rounds():
    frame = sample_frame(300)
    original = build_past_only_features(frame)
    changed = frame.copy()
    changed.loc[200, "multiplier"] = 100000
    revised = build_past_only_features(changed)
    # The feature row for round 200 cannot contain round 200's own outcome.
    pd.testing.assert_series_equal(original.iloc[200], revised.iloc[200])
    # The following row is allowed to use the changed prior outcome.
    assert original.iloc[201].to_numpy().tolist() != revised.iloc[201].to_numpy().tolist()


def test_untimestamped_unordered_data_is_rejected():
    frame = pd.DataFrame({"multiplier": [1.1, 2.0, 1.5]})
    with pytest.raises(ValueError, match="timestamp_utc"):
        chronological_frame(frame)


def test_probability_benchmark_withholds_unvalidated_next_round_probability():
    frame = sample_frame(1200)
    result = evaluate_probability_engines(frame, thresholds=(2.0,))
    assert result["status"] == "completed_diagnostic"
    target = result["thresholds"]["2"]
    assert target["status"] in {"NO_RELIABLE_EDGE", "candidate_requires_replication"}
    assert target["next_round_probability"] is None
    assert "bayesian_beta_binomial" in target["engines"]
    assert "markov_transition" in target["engines"]
