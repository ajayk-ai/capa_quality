"""Stage 1 (offline, no network): TF-IDF + cosine union-find clustering."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from capa_quality.text_utils import normalize


def classical_cluster(descriptions: list[str], threshold: float = 0.55):
    """Union-find clustering over TF-IDF cosine similarity. Returns a group id
    per input row (0-indexed, aligned with `descriptions`) and, per group, its
    member row-indices.

    Every row gets a group — including rows whose normalized text is empty
    (e.g. the raw text is only a reference code or only stopwords): those
    fall outside the TF-IDF vocabulary and simply keep their own singleton
    group instead of being dropped, which previously left their group id as
    `None` and crashed the caller downstream.
    """
    normalized = [normalize(d) for d in descriptions]
    n = len(descriptions)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    valid_idx = [i for i, n_ in enumerate(normalized) if n_.strip()]
    if valid_idx:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf = vec.fit_transform([normalized[i] for i in valid_idx])
        sim = cosine_similarity(tfidf)
        for a in range(len(valid_idx)):
            for b in range(a + 1, len(valid_idx)):
                if sim[a, b] >= threshold:
                    union(valid_idx[a], valid_idx[b])

    groups: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    row_group_id: list[int | None] = [None] * n
    group_members: dict[int, list[int]] = {}
    for gid, (_root, members) in enumerate(groups.items()):
        group_members[gid] = members
        for m in members:
            row_group_id[m] = gid

    return row_group_id, group_members


def pick_representative(descriptions: list[str], members: list[int]) -> str:
    texts = [descriptions[m] for m in members]
    return min(texts, key=lambda d: (len(d), d))
