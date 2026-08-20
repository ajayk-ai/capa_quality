"""
Hybrid duplicate-phenomenon detection for free-text event descriptions.

Stage 1 (classical, offline): normalize text and TF-IDF/cosine cluster it into
candidate groups. This cheaply collapses exact and near-exact phrasing so the
LLM never has to look at 1,000+ raw rows.

Stage 1b (semantic, Gemini embeddings): the Stage-1 *group representatives*
(one short string per candidate group, not every row) are embedded and each
gets its single nearest neighbor surfaced to Stage 2 as an advisory hint —
never a hard merge (see ARCHITECTURE.md for why).

Stage 2 (LLM, Gemini via LangChain): the representatives are sent to Gemini
in batches, asked to (a) merge representatives that describe the same
real-world phenomenon and (b) assign each surviving group a clean, two-level
standard description. A running glossary of groups already created is passed
into every batch so the model reuses a group key instead of creating a
near-duplicate in a later batch. Calls run against a primary model with an
automatic fallback chain to stronger models on failure.

Stage 3 (LLM, Gemini via LangChain, verification pass): once every batch is
done, the full set of distinct phenomenon keys this run produced is shown to
a stronger model in a single call and audited for cross-batch duplicates that
the incremental glossary can miss once it gets large.

The result is mapped back onto every original row via the Stage-1 group id,
so a 1,000-row file costs a handful of LLM calls, not one per row.
"""
from __future__ import annotations

import logging

import pandas as pd

from capa_quality.clustering import classical_cluster, pick_representative
from capa_quality.config import get_settings
from capa_quality.embeddings import compute_embedding_neighbors
from capa_quality.llm_chains import llm_standardize, verify_glossary

logger = logging.getLogger(__name__)

NEW_COLUMNS = ["Phenomenon Group", "Sub Phenomenon Group", "Phenomenon Group Key", "Sub Phenomenon Group Key"]


def run_hybrid_pipeline(
    df: pd.DataFrame,
    text_col: str,
    threshold: float = 0.55,
    batch_size: int = 100,
    progress_cb=None,
    use_embeddings: bool | None = None,
    verify: bool | None = None,
    embedding_threshold: float | None = None,
    model: str | None = None,
    verify_model: str | None = None,
) -> pd.DataFrame:
    """Adds phenomenon-level and sub-phenomenon-level columns to a copy of df:
    'Phenomenon Group' / 'Phenomenon Group Key' (broad defect type, e.g. "Wrong weld
    position") and 'Sub Phenomenon Group' / 'Sub Phenomenon Group Key' (specific
    component + defect, e.g. "Engine mount bolt hole — wrong weld position")."""
    collisions = [c for c in NEW_COLUMNS if c in df.columns]
    if collisions:
        raise ValueError(
            "The input already has column(s) " + ", ".join(collisions) + " — this "
            "pipeline needs to write those columns and won't silently overwrite "
            "existing data (this usually means you're re-uploading a file this tool "
            "already tagged). Rename or drop those columns first."
        )

    settings = get_settings()
    if use_embeddings is None:
        use_embeddings = settings.enable_embeddings
    if verify is None:
        verify = settings.enable_verification
    if embedding_threshold is None:
        embedding_threshold = settings.embedding_similarity_threshold

    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str)
    mask = df[text_col].str.strip() != ""

    descriptions = df.loc[mask, text_col].tolist()
    row_group_id, group_members = classical_cluster(descriptions, threshold=threshold)

    ordered_group_ids = sorted(group_members.keys())
    representatives = [pick_representative(descriptions, group_members[gid]) for gid in ordered_group_ids]

    embedding_neighbors = None
    if use_embeddings and len(representatives) > 1:
        try:
            embedding_neighbors = compute_embedding_neighbors(representatives, threshold=embedding_threshold)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding lookup failed (%s); continuing without embedding hints.", exc)

    llm_results = llm_standardize(
        representatives, batch_size=batch_size, progress_cb=progress_cb, model=model,
        embedding_neighbors=embedding_neighbors,
    )

    if verify:
        llm_results = verify_glossary(llm_results, model=verify_model)

    gid_to_llm = {gid: llm_results[pos] for pos, gid in enumerate(ordered_group_ids)}

    for col in NEW_COLUMNS:
        df[col] = None
    idx_list = df.loc[mask].index.tolist()
    for pos, row_idx in enumerate(idx_list):
        gid = row_group_id[pos]
        info = gid_to_llm[gid]
        df.at[row_idx, "Phenomenon Group"] = info["phenomenon_group"]
        df.at[row_idx, "Sub Phenomenon Group"] = info["sub_phenomenon_group"]
        df.at[row_idx, "Phenomenon Group Key"] = info["group_key"]
        df.at[row_idx, "Sub Phenomenon Group Key"] = info["sub_group_key"]

    # place the new columns right after the source text column instead of at the end
    cols = [c for c in df.columns if c not in NEW_COLUMNS]
    text_col_pos = cols.index(text_col)
    cols[text_col_pos + 1:text_col_pos + 1] = NEW_COLUMNS
    df = df[cols]

    return df
