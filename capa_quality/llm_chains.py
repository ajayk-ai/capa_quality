"""Stage 2 (classification) and Stage 3 (glossary verification) — both built
as LangChain structured-output chains over `ChatGoogleGenerativeAI`, with a
per-model retry budget (`max_retries`) and an automatic escalation chain to
stronger fallback models via `Runnable.with_fallbacks`.
"""
from __future__ import annotations

import logging

from capa_quality.config import get_settings, inject_truststore, require_api_key
from capa_quality.prompts import CLASSIFY_SYSTEM_PROMPT, VERIFY_SYSTEM_PROMPT
from capa_quality.schemas import ClassificationBatch, MergeBatch
from capa_quality.taxonomy import SEED_PHENOMENON_TAXONOMY

logger = logging.getLogger(__name__)


def _build_chat_model(model_name: str, api_key: str, temperature: float = 0.0):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
        max_retries=3,
    )


def _structured_chain(model_names: list[str], schema, api_key: str):
    """Chain that tries `model_names[0]` first (with its own internal retry
    budget) and escalates to the next model in the list on failure, up to
    exhausting the whole chain."""
    chains = [_build_chat_model(m, api_key).with_structured_output(schema) for m in model_names]
    chain = chains[0]
    if len(chains) > 1:
        chain = chain.with_fallbacks(chains[1:])
    return chain


def _dedupe_models(primary: str, fallbacks: list[str]) -> list[str]:
    return [primary] + [m for m in fallbacks if m != primary]


def llm_standardize(
    representatives: list[str],
    batch_size: int = 100,
    progress_cb=None,
    model: str | None = None,
    fallback_models: list[str] | None = None,
    embedding_neighbors: list[tuple[int, float] | None] | None = None,
) -> list[dict]:
    """representatives: list of candidate-group representative strings.
    Returns: list of {"group_key", "phenomenon_group", "sub_group_key",
    "sub_phenomenon_group"} aligned 1:1 with `representatives`.

    A batch that fails on every model in the fallback chain, or an item with
    a malformed/out-of-range/duplicate index, is logged and falls back to an
    "ungrouped" placeholder for just that item — it never aborts the whole
    run and loses already-completed (already-paid-for) batches.

    `embedding_neighbors`, if given, is aligned with `representatives`: for
    position i, `(j, score)` means representative j is i's most similar match
    by embedding. Since representatives are processed strictly in position
    order, only backward references (j < i, already classified) can be
    resolved into a useful hint — it's appended to item i's prompt text
    pointing at j's already-assigned group, for the model to accept or reject.
    """
    inject_truststore()
    from langchain_core.messages import HumanMessage, SystemMessage

    api_key = require_api_key()
    settings = get_settings()
    primary = model or settings.gemini_model
    fallbacks = fallback_models if fallback_models is not None else settings.gemini_fallback_models
    models = _dedupe_models(primary, fallbacks)
    chain = _structured_chain(models, ClassificationBatch, api_key)

    results: list[dict | None] = [None] * len(representatives)
    # Pre-load batch 1's glossary with Bullmachine's standard categories
    # (capa_quality/taxonomy.py) instead of starting empty — grounds the
    # model in real, already-used category names from the first call instead
    # of it inventing wording for common defect types cold, batch by batch.
    glossary: dict[str, str] = dict(SEED_PHENOMENON_TAXONOMY) if settings.seed_taxonomy else {}
    sub_glossary: dict[str, tuple[str, str]] = {}

    n_batches = (len(representatives) + batch_size - 1) // batch_size
    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, len(representatives))
        batch = representatives[start:end]

        glossary_text = "\n".join(f"- {k}: {v}" for k, v in glossary.items()) or "(none yet)"
        sub_glossary_text = "\n".join(
            f"- {k} [{parent}]: {v}" for k, (parent, v) in sub_glossary.items()
        ) or "(none yet)"

        def item_line(local_i: int) -> str:
            gid = start + local_i
            text = representatives[gid]
            hint = ""
            if embedding_neighbors is not None:
                neighbor = embedding_neighbors[gid]
                if neighbor is not None:
                    neighbor_gid, score = neighbor
                    neighbor_result = results[neighbor_gid]
                    if neighbor_gid < gid and neighbor_result is not None:
                        hint = (
                            f" [embedding hint: {score:.2f} similar to existing group "
                            f"'{neighbor_result['group_key']}' ({neighbor_result['phenomenon_group']!r}, "
                            f"from: {representatives[neighbor_gid]!r})]"
                        )
            return f"{local_i}: {text}{hint}"

        items_text = "\n".join(item_line(i) for i in range(len(batch)))

        prompt = (
            f"EXISTING PHENOMENON GROUPS:\n{glossary_text}\n\n"
            f"EXISTING SUB-PHENOMENON GROUPS (format: sub_group_key [parent group_key]: description):\n"
            f"{sub_glossary_text}\n\n"
            f"NEW ITEMS:\n{items_text}\n"
        )

        parsed_items = []
        try:
            response = chain.invoke(
                [SystemMessage(content=CLASSIFY_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            parsed_items = response.items
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Batch %d/%d failed on every model in %s (%s); its items fall back to ungrouped.",
                b + 1, n_batches, models, exc,
            )

        seen_indices: set[int] = set()
        for item in parsed_items:
            if not (0 <= item.index < len(batch)) or item.index in seen_indices:
                logger.warning(
                    "Dropping malformed item (index=%r) from batch %d/%d — out of range or duplicate.",
                    item.index, b + 1, n_batches,
                )
                continue
            seen_indices.add(item.index)
            gid = start + item.index
            results[gid] = {
                "group_key": item.group_key,
                "phenomenon_group": item.phenomenon_group,
                "sub_group_key": item.sub_group_key,
                "sub_phenomenon_group": item.sub_phenomenon_group,
            }
            glossary[item.group_key] = item.phenomenon_group
            sub_glossary[item.sub_group_key] = (item.group_key, item.sub_phenomenon_group)

        if progress_cb:
            progress_cb(end, len(representatives))

    for i, r in enumerate(results):
        if r is None:
            results[i] = {
                "group_key": f"ungrouped_{i}",
                "phenomenon_group": representatives[i],
                "sub_group_key": f"ungrouped_{i}",
                "sub_phenomenon_group": representatives[i],
            }

    return results  # type: ignore[return-value]


def verify_glossary(
    llm_results: list[dict],
    model: str | None = None,
    fallback_models: list[str] | None = None,
) -> list[dict]:
    """Stage 3: audit the full set of distinct phenomenon keys this run
    produced in one call to a stronger model, and merge any cross-batch
    duplicates it finds. Best-effort — if the call fails, the unverified
    glossary is kept rather than failing the run."""
    distinct: dict[str, str] = {}
    for r in llm_results:
        distinct.setdefault(r["group_key"], r["phenomenon_group"])
    if len(distinct) <= 1:
        return llm_results

    inject_truststore()
    from langchain_core.messages import HumanMessage, SystemMessage

    api_key = require_api_key()
    settings = get_settings()
    primary = model or settings.gemini_verify_model
    fallbacks = fallback_models if fallback_models is not None else settings.gemini_verify_fallback_models
    models = _dedupe_models(primary, fallbacks)
    chain = _structured_chain(models, MergeBatch, api_key)

    items_text = "\n".join(f"- {k}: {v}" for k, v in sorted(distinct.items()))

    try:
        response = chain.invoke([SystemMessage(content=VERIFY_SYSTEM_PROMPT), HumanMessage(content=items_text)])
        merges = response.merges
    except Exception as exc:  # noqa: BLE001
        logger.warning("Verification pass failed (%s); keeping the unverified glossary.", exc)
        return llm_results

    valid_keys = set(distinct)
    remap: dict[str, str] = {}
    for m in merges:
        if m.duplicate_key in valid_keys and m.canonical_key in valid_keys and m.duplicate_key != m.canonical_key:
            remap[m.duplicate_key] = m.canonical_key

    if not remap:
        return llm_results

    def resolve(key: str) -> str:
        seen = set()
        while key in remap and key not in seen:
            seen.add(key)
            key = remap[key]
        return key

    canonical_desc = {k: v for k, v in distinct.items() if k not in remap}
    for r in llm_results:
        canon = resolve(r["group_key"])
        r["group_key"] = canon
        if canon in canonical_desc:
            r["phenomenon_group"] = canonical_desc[canon]

    return llm_results
