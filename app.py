from pathlib import Path

import pandas as pd
import streamlit as st

from src.app_predict import ModelUnavailable, load_model, predict, results_csv, verdict, why
from src.grant_parser import grant_from_text, parse_grant_file

SAMPLE = Path(__file__).parent / "Ardook_hidden_test_grants.xlsx"
MIN_WORDS = 8
MARKS = {"Strong match": "**Strong match**", "Possible match": "**Possible match**",
         "Not a match": "Not a match"}

st.set_page_config(page_title="Ardook", layout="centered")


@st.cache_resource(show_spinner=False)
def load_classifier():
    return load_model()


st.markdown("Matching grants for **Ardook Data**, an early-stage, woman-led U.S. AI startup")

mode = st.segmented_control("Input", ["Upload table", "Paste grant"], default="Upload table",
                            required=True, label_visibility="collapsed")

grants = None
try:
    if mode == "Upload table":
        upload = st.file_uploader("Grant table", type=["csv", "tsv", "xlsx"],
                                  label_visibility="collapsed")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("One grant per row, with a name and an eligibility or description column.")
            if SAMPLE.exists():
                st.download_button("Sample file", SAMPLE.read_bytes(), file_name="sample_grants.xlsx",
                                   type="tertiary", icon=":material/download:")
        if upload is not None:
            grants = parse_grant_file(upload.getvalue(), upload.name)
    else:
        text = st.text_area("Grant", height=160, label_visibility="collapsed",
                            placeholder="Paste a grant's description and who can apply")
        st.button("Check grant", type="primary")
        if text.strip():
            if len(text.split()) < MIN_WORDS:
                st.info("Add more detail, like who can apply, to get a reliable result.")
            else:
                grants = grant_from_text(text)
except ValueError as exc:
    st.error(str(exc))
except Exception:
    st.error("This file couldn't be read. Upload a .csv, .tsv or .xlsx file with a header row.")

if grants is not None:
    first_run = not st.session_state.get("model_ready")
    message = "Loading the matching model (a few seconds the first time)" if first_run else "Checking"
    with st.spinner(message):
        try:
            model = load_classifier()
        except ModelUnavailable as exc:
            st.error(str(exc))
            st.stop()
        try:
            predictions = predict(model, grants)
        except ValueError as exc:
            st.error(f"These grants couldn't be checked: {exc}")
            st.stop()
    st.session_state["model_ready"] = True
    predictions["verdict"] = [verdict(row, model.threshold) for _, row in predictions.iterrows()]
    predictions["why"] = [why(row, details) for (_, row), details
                          in zip(predictions.iterrows(), grants["core_requirements"])]
    st.space("medium")

    if mode == "Paste grant":
        result = predictions.iloc[0]
        with st.container(border=True):
            st.caption(result["program"])
            st.subheader(result["verdict"])
            st.caption(result["why"])
    else:
        if (grants["core_requirements"] == "").all():
            st.warning("No eligibility or description column was found, so these results "
                       "may not be reliable.")
        matches = int(predictions["match"].sum())
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{matches} of {len(predictions)}** grants match")
            st.download_button("Download CSV", results_csv(predictions, model.threshold),
                               file_name="ardook_grant_results.csv", mime="text/csv",
                               type="tertiary", icon=":material/download:")
        table = pd.DataFrame({"#": predictions["grant_id"].astype(str),
                              "Grant": predictions["program"],
                              "Result": predictions["verdict"].map(MARKS),
                              "Why": predictions["why"]})
        st.table(table, hide_index=True, border="horizontal", alt="Grant results for Ardook Data")
