import numpy as np
import pandas as pd

from src.pattern_agents import (
    streak_agent, transition_agent, rolling_regime_agent,
    dependence_agent, distribution_drift_agent, permutation_dependence_agent, run_pattern_agents,
)


def make_frame(n=1200):
    rng = np.random.default_rng(9)
    values = np.where(rng.random(n) < 0.48, 1 + rng.random(n), 2 + rng.exponential(1, n))
    return pd.DataFrame({"multiplier": values})


def test_streak_agent_counts_current_streak():
    frame = pd.DataFrame({"multiplier": [1.1, 1.5, 2.1, 1.2, 1.3]})
    result = streak_agent(frame)
    assert result["current_below_threshold_streak"] == 2


def test_transition_agent_returns_smoothed_rows():
    result = transition_agent(make_frame())
    assert len(result["transition_counts"]) == 2
    assert all(abs(sum(row) - 1) < 1e-9 for row in result["smoothed_transition_rates"])


def test_regime_and_drift_agents_run():
    frame = make_frame()
    assert rolling_regime_agent(frame)["window"] == 100
    assert distribution_drift_agent(frame)["window"] == 500
    assert "autocorrelation_by_lag" in dependence_agent(frame)


def test_agent_bundle_has_five_specialists():
    result = run_pattern_agents(make_frame())
    assert len(result) == 6


def test_permutation_dependence_agent_reports_valid_p_value():
    result = permutation_dependence_agent(make_frame(), permutations=99)
    assert 0 < result["two_sided_permutation_p_value"] <= 1
    assert result["permutations"] == 99
