def readiness_report(frame):
    required = {"multiplier"}
    missing = sorted(required - set(frame.columns))
    return {
        "has_required_fields": not missing,
        "missing_fields": missing,
        "has_round_ids": "round_id" in frame.columns,
        "has_timestamps": "timestamp_utc" in frame.columns,
        "has_source_metadata": "source" in frame.columns,
        "caveat": "A dataset audit cannot prove that a game is fair or independently verify its RNG."
    }
