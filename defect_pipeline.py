"""
Hybrid duplicate-phenomenon detection for free-text event descriptions.

Stage 1 (classical, offline): normalize text and TF-IDF/cosine cluster it into
candidate groups. This cheaply collapses exact and near-exact phrasing so the
LLM never has to look at 1,000+ raw rows.

Stage 2 (LLM, Gemini): shown only the small list of *candidate-group
representatives*, asked to (a) merge representatives that describe the same
real-world phenomenon even when they share little vocabulary, and (b) assign
each surviving group a clean standard description. A running glossary of
groups already created is passed into every batch so the model reuses a group
key instead of creating a near-duplicate in a later batch.

The result is mapped back onto every original row via the Stage-1 group id,
so a 1,000-row file costs a handful of LLM calls, not one per row.
"""
import json
import os
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REF_CODE_RE = re.compile(r"\(?\bCE-[A-Z]+-\d+\)?", re.IGNORECASE)
PUNCT_RE = re.compile(r"[^a-z0-9\s]")

ABBREV = {
    "cyl": "cylinder", "cylr": "cylinder",
    "hyd": "hydraulic",
    "assy": "assembly", "asly": "assembly", "assly": "assembly",
    "wldg": "welding", "wld": "weld",
    "qty": "quantity",
    "bho": "backhoe", "bhl": "backhoe loader",
    "ssl": "skid steer loader",
    "rh": "right hand", "lh": "left hand",
    "brkt": "bracket", "bkt": "bracket",
    "elec": "electrical",
    "eng": "engine",
    "compt": "compartment",
    "misalign": "misaligned",
    "recd": "received", "rcvd": "received",
    "dept": "department",
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "of", "for", "with", "by", "from", "and", "or",
    "not", "no", "found", "observed", "noticed", "while", "due", "than",
    "as", "it", "its", "this", "that", "there", "issue", "problem",
}

MANUAL_STEM = {
    "leakage": "leak", "leaking": "leak", "leaks": "leak", "leaked": "leak",
    "seepage": "leak", "seeping": "leak",
    "damage": "damage", "damaged": "damage", "damages": "damage",
    "cracked": "crack", "cracking": "crack", "cracks": "crack",
    "welding": "weld", "welded": "weld", "welds": "weld",
    "grinding": "grind", "grinded": "grind", "ground": "grind",
    "missing": "missing", "miss": "missing",
    "loose": "loose", "loosen": "loose", "loosening": "loose",
    "misaligned": "misalign", "misalignment": "misalign",
    "assembling": "assemble", "assembled": "assemble",
    "fouling": "foul", "fouled": "foul",
    "bent": "bend", "bending": "bend",
    "scratches": "scratch", "scratched": "scratch",
    "dented": "dent", "denting": "dent",
    "reworked": "rework", "reworking": "rework",
    "replaced": "replace", "replacement": "replace",
}


def normalize(text: str) -> str:
    text = REF_CODE_RE.sub(" ", text)
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    out = []
    for tok in text.split():
        tok = ABBREV.get(tok, tok)
        for word in tok.split():
            word = MANUAL_STEM.get(word, word)
            if word not in STOPWORDS and len(word) > 1:
                out.append(word)
    return " ".join(out)


def classical_cluster(descriptions: list[str], threshold: float = 0.55):
    """Union-find clustering over TF-IDF cosine similarity. Returns a group id
    per input row (0-indexed, aligned with `descriptions`) and, per group, its
    member row-indices."""
    normalized = [normalize(d) for d in descriptions]
    valid_idx = [i for i, n in enumerate(normalized) if n.strip()]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    tfidf = vec.fit_transform([normalized[i] for i in valid_idx])
    sim = cosine_similarity(tfidf)

    n = len(valid_idx)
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

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for local_i in range(n):
        root = find(local_i)
        groups.setdefault(root, []).append(valid_idx[local_i])

    row_group_id = [None] * len(descriptions)
    group_members: dict[int, list[int]] = {}
    for gid, (_root, members) in enumerate(groups.items()):
        group_members[gid] = members
        for m in members:
            row_group_id[m] = gid

    return row_group_id, group_members


def pick_representative(descriptions: list[str], members: list[int]) -> str:
    texts = [descriptions[m] for m in members]
    return min(texts, key=lambda d: (len(d), d))


LLM_SYSTEM_PROMPT = """You are standardizing free-text manufacturing quality-defect \
descriptions for a CAPA (corrective/preventive action) system.

You will be given a numbered list of NEW candidate descriptions, plus two glossaries \
already built from earlier items in this same file. For each NEW item, produce a \
TWO-LEVEL classification:

1. PHENOMENON (broad defect type, e.g. "Wrong weld position", "Hydraulic oil leak", \
   "Component foul / interference", "Excess gap / fitment", "Part missing", \
   "Component damaged", "Spool / lever struck up"). This is the general category — \
   reuse an EXISTING "group_key" whenever the item is the same broad defect type, \
   REGARDLESS of which component or assembly it happens on.

2. SUB-PHENOMENON (the specific recurring issue: which component + the defect on it, \
   e.g. "Engine mount bolt hole — wrong weld position", "Oil tank flange nipple — \
   wrong weld position", "Rear door camera mount bracket — wrong weld position"). \
   Two items are the SAME sub-phenomenon ONLY if they are the same defect on the \
   same specific part/assembly (wording, side LH/RH, or a reference code may differ). \
   A different component with the same broad phenomenon is always a DIFFERENT \
   sub-phenomenon, even though it shares the same "group_key" above. Reuse an \
   EXISTING "sub_group_key" only for a genuine repeat of that exact component-level \
   issue; otherwise invent a new one.

Rules:
- group_key and sub_group_key are short snake_case identifiers.
- standard_description and sub_phenomenon are clean, human-readable, concise, no \
  reference codes, no side-specific LH/RH unless the side is the defining detail.
- sub_phenomenon should name the component/part explicitly — it is what someone \
  would search for to find every occurrence of this exact recurring issue.
- Do not merge sub-phenomena across different parts just because they share generic \
  words (e.g. "foul", "leak", "bend") — only the phenomenon level is that broad.
- Logistics/process notes that are not physical defects (e.g. "not offered", \
  "part not available", "same serial number offered") get group_key/sub_group_key \
  starting with "note_" and descriptions that say what they are.

Return ONLY a JSON array, one object per NEW item, in the same order given, each \
shaped exactly like:
{"index": <int, the item's index as given>, "group_key": "<snake_case_key>", \
"standard_description": "<Clean Phenomenon Description>", \
"sub_group_key": "<snake_case_key>", "sub_phenomenon": "<Clean Sub-Phenomenon Description>"}
No prose, no markdown fences, just the JSON array.
"""


def _get_client():
    from google import genai
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
            "(https://aistudio.google.com/apikey)."
        )
    return genai.Client(api_key=api_key)


def llm_standardize(representatives: list[str], batch_size: int = 100, progress_cb=None):
    """representatives: list of candidate-group representative strings.
    Returns: list of {"group_key", "standard_description", "sub_group_key",
    "sub_phenomenon"} aligned 1:1 with `representatives`."""
    import truststore
    truststore.inject_into_ssl()

    client = _get_client()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    results: list[dict] = [None] * len(representatives)
    glossary: dict[str, str] = {}  # group_key -> standard_description
    sub_glossary: dict[str, tuple[str, str]] = {}  # sub_group_key -> (group_key, sub_phenomenon)

    n_batches = (len(representatives) + batch_size - 1) // batch_size
    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, len(representatives))
        batch = representatives[start:end]

        glossary_text = "\n".join(f"- {k}: {v}" for k, v in glossary.items()) or "(none yet)"
        sub_glossary_text = "\n".join(
            f"- {k} [{parent}]: {v}" for k, (parent, v) in sub_glossary.items()
        ) or "(none yet)"
        items_text = "\n".join(f"{i}: {representatives[start + i]}" for i in range(len(batch)))

        prompt = (
            f"EXISTING PHENOMENON GROUPS:\n{glossary_text}\n\n"
            f"EXISTING SUB-PHENOMENON GROUPS (format: sub_group_key [parent group_key]: description):\n"
            f"{sub_glossary_text}\n\n"
            f"NEW ITEMS:\n{items_text}\n"
        )

        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={
                "system_instruction": LLM_SYSTEM_PROMPT,
                "response_mime_type": "application/json",
                "temperature": 0,
            },
        )

        text = response.text.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Gemini returned non-JSON output: {text[:500]}") from e

        for item in parsed:
            local_i = item["index"]
            gid = start + local_i
            key = item["group_key"]
            std = item["standard_description"]
            sub_key = item["sub_group_key"]
            sub_phenomenon = item["sub_phenomenon"]
            results[gid] = {
                "group_key": key,
                "standard_description": std,
                "sub_group_key": sub_key,
                "sub_phenomenon": sub_phenomenon,
            }
            glossary[key] = std
            sub_glossary[sub_key] = (key, sub_phenomenon)

        if progress_cb:
            progress_cb(end, len(representatives))

    for i, r in enumerate(results):
        if r is None:
            results[i] = {
                "group_key": f"ungrouped_{i}",
                "standard_description": representatives[i],
                "sub_group_key": f"ungrouped_{i}",
                "sub_phenomenon": representatives[i],
            }

    return results


NEW_COLUMNS = ["Standard Description", "Sub Phenomena", "Defect Group Key", "Sub Phenomenon Key"]


def run_hybrid_pipeline(df: pd.DataFrame, text_col: str, threshold: float = 0.55,
                         batch_size: int = 100, progress_cb=None) -> pd.DataFrame:
    """Adds phenomenon-level and sub-phenomenon-level columns to a copy of df:
    'Standard Description' / 'Defect Group Key' (broad defect type, e.g. "Wrong weld
    position") and 'Sub Phenomena' / 'Sub Phenomenon Key' (specific component + defect,
    e.g. "Engine mount bolt hole — wrong weld position")."""
    df = df.copy()
    df[text_col] = df[text_col].fillna("").astype(str)
    mask = df[text_col].str.strip() != ""

    descriptions = df.loc[mask, text_col].tolist()
    row_group_id, group_members = classical_cluster(descriptions, threshold=threshold)

    ordered_group_ids = sorted(group_members.keys())
    representatives = [pick_representative(descriptions, group_members[gid]) for gid in ordered_group_ids]

    llm_results = llm_standardize(representatives, batch_size=batch_size, progress_cb=progress_cb)
    gid_to_llm = {gid: llm_results[pos] for pos, gid in enumerate(ordered_group_ids)}

    for col in NEW_COLUMNS:
        df[col] = None
    idx_list = df.loc[mask].index.tolist()
    for pos, row_idx in enumerate(idx_list):
        gid = row_group_id[pos]
        info = gid_to_llm[gid]
        df.at[row_idx, "Standard Description"] = info["standard_description"]
        df.at[row_idx, "Sub Phenomena"] = info["sub_phenomenon"]
        df.at[row_idx, "Defect Group Key"] = info["group_key"]
        df.at[row_idx, "Sub Phenomenon Key"] = info["sub_group_key"]

    # place the new columns right after the source text column instead of at the end
    cols = [c for c in df.columns if c not in NEW_COLUMNS]
    text_col_pos = cols.index(text_col)
    cols[text_col_pos + 1:text_col_pos + 1] = NEW_COLUMNS
    df = df[cols]

    return df
