import streamlit as st
import pandas as pd
from src.validation import validate_frame
from src.agents import run_agents

st.set_page_config(page_title="Aviator Research Suite", layout="wide")
st.title("Aviator Research Suite")
st.caption("Research and data-quality analysis only — not a betting or prediction tool.")
upload = st.file_uploader("Upload an authorized CSV dataset", type=["csv"])
if upload:
    df = pd.read_csv(upload)
    errors = validate_frame(df)
    if errors:
        st.error("Dataset validation failed")
        for error in errors:
            st.write(f"- {error}")
    else:
        st.success(f"Loaded {len(df)} valid rows")
        reports = run_agents(df)
        st.subheader("Specialist agent reports")
        for name, report in reports.items():
            with st.expander(name.replace("_", " ").title()):
                st.json(report)
        st.subheader("Multiplier distribution")
        st.bar_chart(df["multiplier"].value_counts(bins=20).sort_index())
else:
    st.info("Upload a CSV containing a numeric 'multiplier' column to begin.")
