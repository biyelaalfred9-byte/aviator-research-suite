import streamlit as st
import pandas as pd
from src.validation import validate_frame
from src.agents import run_agents

st.set_page_config(page_title="Aviator Research Suite", layout="wide")
st.title("Aviator Research Suite")
st.caption(
    "Historical crash-game research only. Probability estimates are diagnostic, "
    "not predictions of a cryptographic RNG or betting advice."
)
upload = st.file_uploader("Upload an authorized CSV dataset", type=["csv"])
if upload:
    df = pd.read_csv(upload)
    errors = validate_frame(df)
    if errors:
        st.error("Dataset validation failed")
        for error in errors:
            st.write(f"- {error}")
    else:
        st.success(f"Loaded {len(df):,} valid rows")
        reports = run_agents(df)

        st.subheader("Probability engine benchmark")
        probability = reports.get("probability_engine_agent", {})
        if probability.get("status") == "completed_diagnostic":
            st.write(
                f"Chronological holdout: {probability['train_rows']:,} training rows "
                f"and {probability['holdout_rows']:,} unseen test rows."
            )
            for threshold, result in probability.get("thresholds", {}).items():
                with st.expander(f"Target {threshold}x — {result.get('status', 'unknown')}"):
                    st.json(result)
        else:
            st.warning(probability.get("reason", probability.get("status", "Benchmark unavailable")))

        st.subheader("Pattern and specialist agents")
        for name, report in reports.items():
            if name == "probability_engine_agent":
                continue
            with st.expander(name.replace("_", " ").title()):
                st.json(report)

        st.subheader("Multiplier distribution")
        st.bar_chart(df["multiplier"].value_counts(bins=20).sort_index())
else:
    st.info(
        "Upload an authorized CSV containing a numeric multiplier column and "
        "verified chronological timestamps or sequence order."
    )
