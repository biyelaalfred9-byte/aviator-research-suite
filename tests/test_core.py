import pandas as pd
from src.validation import validate_frame
from src.analytics import summarize
from src.agents import run_agents

def test_validation_accepts_basic_data():
    df = pd.DataFrame({"multiplier": [1.2, 2.5, 3.0]})
    assert validate_frame(df) == []

def test_validation_rejects_nonpositive():
    df = pd.DataFrame({"multiplier": [1.0, 0.0]})
    assert validate_frame(df)

def test_summary_thresholds():
    report = summarize(pd.DataFrame({"multiplier": [1.0, 2.0, 5.0]}))
    assert report["count"] == 3
    assert report["threshold_rates"]["2"] == 2 / 3

def test_research_agent_suite_present():
    reports = run_agents(pd.DataFrame({"multiplier": [1.2, 2.2, 3.4]}))
    assert "probability_engine_agent" in reports
    assert "streak_pattern_agent" in reports
    assert "transition_pattern_agent" in reports
    assert "permutation_dependence_agent" in reports
    assert "coordinator_agent" in reports
