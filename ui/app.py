import io

import pandas as pd
import streamlit as st

from capa_quality import NEW_COLUMNS, run_hybrid_pipeline
from capa_quality.config import get_settings
from ui.components import callout, inject_css, page_icon_path, render_footer, render_hero, section_title

st.set_page_config(
    page_title="CAPA Quality — Defect Standardizer",
    page_icon=page_icon_path(),
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

settings = get_settings()

render_hero(
    title="CAPA Quality — Defect Standardizer",
    subtitle="Turns messy defect descriptions into clean, consistent categories — ready to filter and export.",
    badges=["AI-powered", "Two-level tagging", "Excel export"],
)

if "result_df" not in st.session_state:
    st.session_state.result_df = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# Every tuning knob (thresholds, batch size, which Gemini models to use) comes
# straight from .env — not exposed in the UI. Change .env to retune a
# deployment; end users never see or need these.
threshold = 0.55
batch_size = 100
classify_model = settings.gemini_model
use_embeddings = settings.enable_embeddings
embedding_threshold = float(settings.embedding_similarity_threshold)
verify_model = settings.gemini_verify_model
verify = settings.enable_verification

with st.sidebar:
    section_title("🐂", "Status")

    api_key_set = settings.api_key_configured
    if not api_key_set:
        st.warning("Not connected — ask your admin to set up the API key.", icon="⚠️")
    else:
        st.success("Ready.", icon="✅")

    st.caption("Upload a file, then click Run.")

    has_upload = st.session_state.get(f"uploader_{st.session_state.uploader_key}") is not None
    if st.session_state.result_df is not None or has_upload:
        st.divider()
        if st.button("🗑️ Clear uploaded data", width='stretch'):
            st.session_state.result_df = None
            st.session_state.uploader_key += 1
            st.rerun()
        st.caption("Nothing is written to disk — this just frees the file from memory now, instead of waiting for the session to end.")

# Bumping the widget key drops Streamlit's in-memory reference to the
# previous upload, so "Clear uploaded data" actually releases it rather than
# leaving it held until the browser session itself ends.
with st.container(border=True):
    section_title("📁", "Upload")
    uploaded = st.file_uploader(
        "CSV or Excel", type=["csv", "xlsx", "xls"], label_visibility="collapsed",
        key=f"uploader_{st.session_state.uploader_key}",
    )

if uploaded is not None:
    if uploaded.name.lower().endswith(".csv"):
        raw_df = pd.read_csv(uploaded)
    else:
        raw_df = pd.read_excel(uploaded)

    with st.container(border=True):
        section_title("🔎", "Run")
        st.caption(f"{len(raw_df):,} rows loaded.")
        with st.expander("Preview raw data"):
            st.dataframe(raw_df.head(20), width='stretch')

        default_col = "Event Description" if "Event Description" in raw_df.columns else raw_df.columns[0]
        text_col = st.selectbox(
            "Description column",
            options=list(raw_df.columns),
            index=list(raw_df.columns).index(default_col),
        )

        run = st.button("🚀 Run", type="primary", disabled=not api_key_set)

        if run:
            progress = st.progress(0.0, text="Standardizing...")

            def on_progress(done, total):
                progress.progress(done / total, text=f"Standardizing: {done}/{total}")

            try:
                with st.spinner("This can take a minute for large files..."):
                    result_df = run_hybrid_pipeline(
                        raw_df, text_col, threshold=threshold, batch_size=int(batch_size),
                        progress_cb=on_progress,
                        use_embeddings=use_embeddings, verify=verify,
                        embedding_threshold=embedding_threshold,
                        model=classify_model, verify_model=verify_model,
                    )
                st.session_state.result_df = result_df
                progress.progress(1.0, text="Done")
            except ValueError as e:
                st.error(f"{e}")
            except Exception as e:
                st.error(f"Failed: {e}")

# Results held in session state can outlive the code that produced them — e.g.
# the server is hot-reloaded mid-session after the tag columns were renamed,
# leaving a DataFrame with the old column names. Drop those rather than letting
# every downstream lookup blow up with a raw KeyError traceback.
if st.session_state.result_df is not None:
    stale_cols = [c for c in NEW_COLUMNS if c not in st.session_state.result_df.columns]
    if stale_cols:
        st.session_state.result_df = None
        st.warning("Those results came from an older version of the app. Please run again.", icon="⚠️")

if st.session_state.result_df is not None:
    result_df = st.session_state.result_df
    st.divider()
    section_title("📊", "Results")

    n_phenomena = result_df["Phenomenon Group"].nunique()
    n_sub = result_df["Sub Phenomenon Group"].nunique()
    n_rows = len(result_df)

    m1, m2, m3 = st.columns(3)
    m1.metric("Events tagged", f"{n_rows:,}")
    m2.metric("Defect types", f"{n_phenomena:,}")
    m3.metric("Specific issues", f"{n_sub:,}")

    # When the AI call fails the pipeline degrades to an "ungrouped_" placeholder
    # per row rather than crashing — good for resilience, but the result looks
    # like a normal (if useless) categorisation. Say so plainly instead of
    # letting raw descriptions masquerade as categories.
    n_ungrouped = int(result_df["Phenomenon Group Key"].astype(str).str.startswith("ungrouped_").sum())
    if n_ungrouped:
        st.error(
            f"**{n_ungrouped:,} of {n_rows:,} events could not be categorised.** The AI service "
            "did not respond — usually an expired API key or exhausted quota/billing credits. "
            "The rows below fall back to the raw description text, not real groups. "
            "Check the API key, then run again.",
            icon="🚫",
        )

    pareto = (
        result_df["Phenomenon Group"].value_counts()
        .rename_axis("Phenomenon Group").reset_index(name="Occurrences")
    )
    sub_pareto_all = (
        result_df.groupby(["Phenomenon Group", "Sub Phenomenon Group"]).size()
        .rename("Occurrences").reset_index()
        .sort_values("Occurrences", ascending=False)
    )
    with st.container(border=True):
        section_title("📋", "Defect types")
        st.dataframe(pareto, width='stretch', height=360)

    with st.container(border=True):
        section_title("🔬", "Specific issues")
        drill = st.selectbox("Defect type", options=["(all)"] + list(pareto["Phenomenon Group"]))
        drill_df = sub_pareto_all if drill == "(all)" else sub_pareto_all[sub_pareto_all["Phenomenon Group"] == drill]
        st.dataframe(drill_df, width='stretch', height=360)

    with st.container(border=True):
        section_title("🧮", "Filter results")

        filter_cols = st.columns(3)
        with filter_cols[0]:
            std_filter = st.multiselect(
                "Defect type",
                options=sorted(result_df["Phenomenon Group"].dropna().unique()),
            )

        # Scope the sub-phenomena options to whatever defect type(s) are picked
        # above, so this list only ever shows issues that actually belong to the
        # selected defect type(s) — not every sub-phenomenon in the whole file.
        sub_pool = result_df[result_df["Phenomenon Group"].isin(std_filter)] if std_filter else result_df
        with filter_cols[1]:
            sub_filter = st.multiselect(
                "Specific issue",
                options=sorted(sub_pool["Sub Phenomenon Group"].dropna().unique()),
            )
        exclude_from_extra = {"Phenomenon Group Key", "Sub Phenomenon Group Key", "Phenomenon Group", "Sub Phenomenon Group"}
        other_candidates = [c for c in result_df.columns if c not in exclude_from_extra and result_df[c].nunique() <= 60]
        with filter_cols[2]:
            col_a = st.selectbox("Other filter", options=["(none)"] + other_candidates, index=0)
            val_a = None
            if col_a != "(none)":
                val_a = st.multiselect(f"{col_a}", options=sorted(result_df[col_a].dropna().unique()))

        filtered = result_df
        if std_filter:
            filtered = filtered[filtered["Phenomenon Group"].isin(std_filter)]
        if sub_filter:
            filtered = filtered[filtered["Sub Phenomenon Group"].isin(sub_filter)]
        if col_a != "(none)" and val_a:
            filtered = filtered[filtered[col_a].isin(val_a)]

        st.caption(f"{len(filtered):,} of {n_rows:,} rows")
        st.dataframe(filtered, width='stretch', height=420)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            filtered.to_excel(xl, sheet_name="Tagged Events", index=False)
            pareto.to_excel(xl, sheet_name="Phenomenon Group Pareto", index=False)
            sub_pareto_all.to_excel(xl, sheet_name="Sub-Phenomenon Pareto", index=False)
        st.download_button(
            "⬇️ Download Excel",
            data=buf.getvalue(),
            file_name="standardized_defects.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

if not uploaded and st.session_state.result_df is None:
    callout("Upload a file to get started — nothing is sent until you click <b>Run</b>.")

render_footer("CAPA Quality — Defect Standardizer")
