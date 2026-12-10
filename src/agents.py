from .analytics import summarize
from .fairness import readiness_report
from .ml_audit import chronological_baseline_audit
from .validation import validate_frame

def run_agents(frame):
    """Seven lightweight specialists; all share one supplied dataset."""
    validation = validate_frame(frame)
    reports = {
        "data_agent": {"rows": len(frame), "columns": list(frame.columns)},
        "validation_agent": {"errors": validation, "valid": not validation},
        "statistics_agent": summarize(frame),
        "fairness_agent": readiness_report(frame),
        "ml_audit_agent": chronological_baseline_audit(frame),
        "research_agent": {"scope": "descriptive research", "betting_advice": False},
    }
    reports["coordinator_agent"] = {
        "status": "review_required" if validation else "analysis_complete",
        "specialists": list(reports.keys()),
        "interpretation": "Descriptive findings only; no reliable next-round prediction is implied."
    }
    return reports
