import io

import pandas as pd
import streamlit as st

from capa_quality import run_hybrid_pipeline
from capa_quality.config import get_settings
from ui.components import callout, inject_css, render_footer, render_hero, section_title

st.set_page_config(
    page_title="CAPA Quality — Defect Standardizer",
    page_icon="ui/assets/bulllogo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

settings = get_settings()

render_hero(
    title="CAPA Quality — Defect Standardizer",
    subtitle=(
        "Turn free-text quality-event logs into a clean, two-level defect taxonomy — "
        "<b>Standard Description</b> (broad defect type) and <b>Sub Phenomena</b> "
        "(component + defect) — so Pareto analysis and CAPA prioritization aren't "
        "split across a dozen differently-worded rows for the same issue."
    ),
    badges=["Stage 1 · TF-IDF cluster", "Stage 1b · embedding hints", "Stage 2 · Gemini classify", "Stage 3 · verify"],
)

if "result_df" not in st.session_state:
    st.session_state.result_df = None

MODEL_OPTIONS = [
    "gemini-flash-lite-latest", "gemini-flash-latest", "gemini-2.5-flash",
    "gemini-2.5-pro", "gemini-pro-latest",
    "gemini-3-flash-preview", "gemini-3.1-pro-preview",
]


def _model_default(default_value: str) -> str:
    return default_value if default_value in MODEL_OPTIONS else MODEL_OPTIONS[0]


with st.sidebar:
    section_title("⚙️", "Run configuration")

    api_key_set = settings.api_key_configured
    if not api_key_set:
        st.warning(
            "GEMINI_API_KEY is not set. Copy `.env.example` to `.env` and add your key "
            "from https://aistudio.google.com/apikey, then restart the app.",
            icon="⚠️",
        )
    else:
        st.success("Gemini API key detected.", icon="✅")

    st.markdown("**Stage 1 — offline clustering**")
    threshold = st.slider(
        "Lexical similarity threshold", 0.3, 0.9, 0.55, 0.05,
        help="Higher = only near-identical wording pre-groups before the LLM sees it. "
             "Lower = more merging happens before Gemini even runs (cheaper, less precise).",
    )
    batch_size = st.number_input(
        "Gemini batch size (candidate groups per call)", min_value=20, max_value=300, value=100, step=10,
    )

    st.divider()
    st.markdown("**Models & accuracy**")
    st.caption(
        "The pipeline keeps Gemini calls bounded to candidate groups, not raw rows — "
        "so it's cheap to spend more model quality here for higher accuracy."
    )
    classify_model = st.selectbox(
        "Stage 2 — classification model", options=MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(_model_default(settings.gemini_model)),
        help="Runs once per batch of candidate-group representatives.",
    )
    use_embeddings = st.checkbox(
        "Stage 1b — embedding hints (advisory, not auto-merge)", value=settings.enable_embeddings,
        help="Flags candidate groups that are semantically similar despite sharing no "
             "vocabulary — surfaced to Gemini as a hint it can accept or reject, never "
             "a silent merge (a hard merge at this text's similarity scale is unsafe — "
             "see ARCHITECTURE.md).",
    )
    embedding_threshold = st.slider(
        "Stage 1b embedding hint threshold", 0.80, 0.99, float(settings.embedding_similarity_threshold), 0.01,
        disabled=not use_embeddings,
        help="Below ~0.90 this text's unrelated defects already start scoring high on "
             "shared domain vocabulary alone — keep this high or hints get noisy.",
    )
    verify_model = st.selectbox(
        "Stage 3 — verification model", options=MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(_model_default(settings.gemini_verify_model)),
        help="Runs once at the end over the full glossary to catch cross-batch duplicate phenomenon keys.",
    )
    verify = st.checkbox(
        "Enable Stage 3 verification pass", value=settings.enable_verification,
        help="One extra call over the compact glossary (not the raw rows) — cheap, "
             "catches drift a large file's later batches can introduce.",
    )

st.markdown('<div class="cq-card">', unsafe_allow_html=True)
section_title("📁", "1. Upload a quality-events export")
uploaded = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"], label_visibility="collapsed")
st.markdown("</div>", unsafe_allow_html=True)

if uploaded is not None:
    if uploaded.name.lower().endswith(".csv"):
        raw_df = pd.read_csv(uploaded)
    else:
        raw_df = pd.read_excel(uploaded)

    st.markdown('<div class="cq-card">', unsafe_allow_html=True)
    section_title("🔎", "2. Configure & run")
    st.write(f"Loaded **{len(raw_df):,}** rows, **{len(raw_df.columns)}** columns.")
    with st.expander("Preview raw data", expanded=False):
        st.dataframe(raw_df.head(20), use_container_width=True)

    default_col = "Event Description" if "Event Description" in raw_df.columns else raw_df.columns[0]
    text_col = st.selectbox(
        "Which column holds the free-text description to standardize?",
        options=list(raw_df.columns),
        index=list(raw_df.columns).index(default_col),
    )

    run = st.button("🚀 Run standardization", type="primary", disabled=not api_key_set)
    st.markdown("</div>", unsafe_allow_html=True)

    if run:
        progress = st.progress(0.0, text="Clustering + calling Gemini...")

        def on_progress(done, total):
            progress.progress(done / total, text=f"Standardizing groups: {done}/{total}")

        try:
            with st.spinner("Running hybrid pipeline..."):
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
            st.error(f"Pipeline failed: {e}")

if st.session_state.result_df is not None:
    result_df = st.session_state.result_df
    st.divider()
    section_title("📊", "Results")

    n_phenomena = result_df["Standard Description"].nunique()
    n_sub = result_df["Sub Phenomena"].nunique()
    n_rows = len(result_df)

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows tagged", f"{n_rows:,}")
    m2.metric("Broad phenomena", f"{n_phenomena:,}")
    m3.metric("Sub-phenomena", f"{n_sub:,}")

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

    st.markdown('<div class="cq-card">', unsafe_allow_html=True)
    section_title("📈", "Top recurring phenomena")
    left, right = st.columns([1, 1])
    with left:
        st.bar_chart(top_pareto.set_index("Standard Description")["Occurrences"])
    with right:
        st.dataframe(pareto, use_container_width=True, height=360)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="cq-card">', unsafe_allow_html=True)
    section_title("🔬", "Drill into a phenomenon — sub-phenomena breakdown")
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
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="cq-card">', unsafe_allow_html=True)
    section_title("🧮", "Filter & browse tagged rows")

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
        "⬇️ Download filtered results (.xlsx)",
        data=buf.getvalue(),
        file_name="standardized_defects.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )
    st.markdown("</div>", unsafe_allow_html=True)

if not uploaded and st.session_state.result_df is None:
    callout(
        "Upload a CSV/Excel export above to get started. Stage 1 clusters near-duplicate "
        "wording offline (TF-IDF) at no cost; Stage 2 asks Gemini to merge true duplicates "
        "and assign each a two-level tag. Nothing is sent to Gemini until you click "
        "<b>Run standardization</b>."
    )

render_footer("CAPA Quality — Defect Standardizer · hybrid offline clustering + Gemini via LangChain")
