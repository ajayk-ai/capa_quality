import io
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from defect_pipeline import run_hybrid_pipeline

load_dotenv()

st.set_page_config(page_title="CAPA Quality — Defect Standardizer", layout="wide")
st.title("CAPA Quality — Defect Standardizer")
st.caption(
    "Upload a quality-events export. Stage 1 clusters near-duplicate wording "
    "offline (TF-IDF); Stage 2 asks Gemini to merge true duplicates and assign "
    "each a two-level tag — a broad **Standard Description** (defect type, e.g. "
    "\"Wrong weld position\") and a specific **Sub Phenomena** (component + defect, "
    "e.g. \"Oil tank flange nipple — wrong weld position\"). Then filter/export."
)

if "result_df" not in st.session_state:
    st.session_state.result_df = None

uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])

if uploaded is not None:
    if uploaded.name.lower().endswith(".csv"):
        raw_df = pd.read_csv(uploaded)
    else:
        raw_df = pd.read_excel(uploaded)

    st.write(f"Loaded **{len(raw_df):,}** rows, **{len(raw_df.columns)}** columns.")
    with st.expander("Preview raw data", expanded=False):
        st.dataframe(raw_df.head(20), use_container_width=True)

    default_col = "Event Description" if "Event Description" in raw_df.columns else raw_df.columns[0]
    text_col = st.selectbox(
        "Which column holds the free-text description to standardize?",
        options=list(raw_df.columns),
        index=list(raw_df.columns).index(default_col),
    )

    col1, col2 = st.columns(2)
    with col1:
        threshold = st.slider(
            "Stage-1 lexical similarity threshold", 0.3, 0.9, 0.55, 0.05,
            help="Higher = only near-identical wording pre-groups before the LLM sees it. "
                 "Lower = more merging happens before Gemini even runs (cheaper, less precise).",
        )
    with col2:
        batch_size = st.number_input(
            "Gemini batch size (candidate groups per call)", min_value=20, max_value=300, value=100, step=10,
        )

    api_key_set = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if not api_key_set:
        st.warning(
            "GEMINI_API_KEY is not set. Copy `.env.example` to `.env` and add your key "
            "from https://aistudio.google.com/apikey, then restart the app.",
            icon="⚠️",
        )

    run = st.button("Run standardization", type="primary", disabled=not api_key_set)

    if run:
        progress = st.progress(0.0, text="Clustering + calling Gemini...")

        def on_progress(done, total):
            progress.progress(done / total, text=f"Standardizing groups: {done}/{total}")

        try:
            with st.spinner("Running hybrid pipeline..."):
                result_df = run_hybrid_pipeline(
                    raw_df, text_col, threshold=threshold, batch_size=int(batch_size),
                    progress_cb=on_progress,
                )
            st.session_state.result_df = result_df
            progress.progress(1.0, text="Done")
        except Exception as e:
            st.error(f"Pipeline failed: {e}")

if st.session_state.result_df is not None:
    result_df = st.session_state.result_df
    st.divider()
    st.subheader("Results")

    n_phenomena = result_df["Standard Description"].nunique()
    n_sub = result_df["Sub Phenomena"].nunique()
    n_rows = len(result_df)
    st.write(
        f"**{n_rows:,}** rows collapsed into **{n_phenomena:,}** broad phenomena "
        f"and **{n_sub:,}** specific sub-phenomena."
    )

    pareto = (
        result_df["Standard Description"].value_counts()
        .rename_axis("Standard Description").reset_index(name="Occurrences")
    )
    sub_pareto_all = (
        result_df.groupby(["Standard Description", "Sub Phenomena"]).size()
        .rename("Occurrences").reset_index()
        .sort_values("Occurrences", ascending=False)
    )
    top_pareto = pareto.head(20)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Top recurring phenomena (broad defect type)**")
        st.bar_chart(top_pareto.set_index("Standard Description")["Occurrences"])
    with right:
        st.markdown("**Pareto table**")
        st.dataframe(pareto, use_container_width=True, height=360)

    st.markdown("**Drill into a phenomenon — sub-phenomena breakdown**")
    drill = st.selectbox(
        "Standard Description to drill into",
        options=["(all)"] + list(pareto["Standard Description"]),
    )
    drill_df = sub_pareto_all if drill == "(all)" else sub_pareto_all[sub_pareto_all["Standard Description"] == drill]
    dleft, dright = st.columns([1, 1])
    with dleft:
        top_sub = drill_df.head(20)
        st.bar_chart(top_sub.set_index("Sub Phenomena")["Occurrences"])
    with dright:
        st.dataframe(drill_df, use_container_width=True, height=360)

    st.divider()
    st.markdown("**Filter & browse tagged rows**")

    filter_cols = st.columns(3)
    with filter_cols[0]:
        std_filter = st.multiselect(
            "Standard Description",
            options=sorted(result_df["Standard Description"].dropna().unique()),
        )
    with filter_cols[1]:
        sub_filter = st.multiselect(
            "Sub Phenomena",
            options=sorted(result_df["Sub Phenomena"].dropna().unique()),
        )
    exclude_from_extra = {"Defect Group Key", "Sub Phenomenon Key", "Standard Description", "Sub Phenomena"}
    other_candidates = [c for c in result_df.columns if c not in exclude_from_extra and result_df[c].nunique() <= 60]
    with filter_cols[2]:
        col_a = st.selectbox("Extra filter column", options=["(none)"] + other_candidates, index=0)
        val_a = None
        if col_a != "(none)":
            val_a = st.multiselect(f"Values for {col_a}", options=sorted(result_df[col_a].dropna().unique()))

    filtered = result_df
    if std_filter:
        filtered = filtered[filtered["Standard Description"].isin(std_filter)]
    if sub_filter:
        filtered = filtered[filtered["Sub Phenomena"].isin(sub_filter)]
    if col_a != "(none)" and val_a:
        filtered = filtered[filtered[col_a].isin(val_a)]

    st.write(f"Showing **{len(filtered):,}** of {n_rows:,} rows")
    st.dataframe(filtered, use_container_width=True, height=420)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        filtered.to_excel(xl, sheet_name="Tagged Events", index=False)
        pareto.to_excel(xl, sheet_name="Phenomenon Pareto", index=False)
        sub_pareto_all.to_excel(xl, sheet_name="Sub-Phenomena Pareto", index=False)
    st.download_button(
        "Download filtered results (.xlsx)",
        data=buf.getvalue(),
        file_name="standardized_defects.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
