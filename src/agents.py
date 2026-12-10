from .analytics import summarize
from .fairness import readiness_report
from .ml_audit import chronological_baseline_audit
from .validation import validate_frame
from .pattern_agents import run_pattern_agents
from .probability_engines import evaluate_probability_engines, chronological_frame


def run_agents(frame):
    """Run independent descriptive, pattern and probability research specialists."""
    validation = validate_frame(frame)
    ordered = frame
    if not validation:
        try:
            ordered = chronological_frame(frame)
        except (ValueError, KeyError):
            ordered = frame

    reports = {
        "data_agent": {"rows": len(ordered), "columns": list(ordered.columns)},
        "validation_agent": {"errors": validation, "valid": not validation},
        "statistics_agent": summarize(ordered),
        "fairness_agent": readiness_report(ordered),
        "ml_audit_agent": chronological_baseline_audit(ordered),
    }

    if not validation:
        reports.update(run_pattern_agents(ordered))
        try:
            reports["probability_engine_agent"] = evaluate_probability_engines(
                ordered, thresholds=(2.0, 3.0, 5.0, 10.0)
            )
        except (ValueError, KeyError) as exc:
            reports["probability_engine_agent"] = {
                "status": "not_run",
                "reason": str(exc),
            }
    else:
        reports["pattern_agents"] = {"status": "not_run", "reason": "validation_failed"}
        reports["probability_engine_agent"] = {
            "status": "not_run",
            "reason": "validation_failed",
        }

    reports["research_agent"] = {
        "scope": "descriptive and out-of-sample probability research",
        "betting_advice": False,
        "promotion_rule": (
            "No model is promoted without beating a constant-rate baseline on "
            "holdout Brier score and log loss, AUC above 0.52, and later-period replication."
        ),
    }
    reports["coordinator_agent"] = {
        "status": "review_required" if validation else "analysis_complete",
        "specialists": list(reports.keys()),
        "interpretation": (
            "Historical patterns and probabilities are diagnostic only. "
            "No next-round RNG prediction or guaranteed edge is implied."
        ),
    }
    return reports
