"""Stage 1b: Gemini embeddings, used as an advisory signal only.

See ARCHITECTURE.md ("Stage 1b — embedding hints, not auto-merge") for why
this deliberately never hard-merges candidate groups: on this project's short
technical defect text, unrelated rows already sit around 0.6-0.85 cosine
similarity from shared domain vocabulary alone, so a flat-threshold
transitive merge collapses unrelated groups together.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from capa_quality.config import get_settings

logger = logging.getLogger(__name__)


def _get_embeddings_client(model: str | None = None):
    import truststore
    truststore.inject_into_ssl()
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    settings = get_settings()
    if not settings.api_key_configured:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
            "(https://aistudio.google.com/apikey)."
        )
    return GoogleGenerativeAIEmbeddings(
        model=model or settings.gemini_embedding_model,
        google_api_key=settings.gemini_api_key,
    )


def embed_texts(
    texts: list[str],
    model: str | None = None,
    batch_size: int = 100,
    task_type: str = "CLUSTERING",
    output_dimensionality: int = 768,
    progress_cb=None,
) -> np.ndarray:
    """Embed a list of strings with a Gemini embedding model, batched. Returns
    an (n, output_dimensionality) float32 array aligned with `texts`."""
    client = _get_embeddings_client(model)

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        vectors.extend(
            client.embed_documents(
                chunk, batch_size=len(chunk), task_type=task_type,
                output_dimensionality=output_dimensionality,
            )
        )
        if progress_cb:
            progress_cb(min(start + batch_size, len(texts)), len(texts))

    return np.array(vectors, dtype=np.float32)


def compute_embedding_neighbors(
    representatives: list[str],
    threshold: float = 0.90,
    model: str | None = None,
    batch_size: int = 100,
) -> list[tuple[int, float] | None]:
    """Embed one string per Stage-1 candidate group representative and, for
    each, find its single most-similar *other* representative.

    Returns a list aligned with `representatives`: `(neighbor_position,
    similarity)` if the best match is at or above `threshold`, else `None`.
    """
    n = len(representatives)
    if n <= 1:
        return [None] * n

    vectors = embed_texts(representatives, model=model, batch_size=batch_size)
    sim = cosine_similarity(vectors)
    np.fill_diagonal(sim, -1.0)

    neighbors: list[tuple[int, float] | None] = []
    for i in range(n):
        j = int(np.argmax(sim[i]))
        score = float(sim[i, j])
        neighbors.append((j, score) if score >= threshold else None)
    return neighbors
