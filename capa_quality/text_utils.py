"""Offline text normalization shared by Stage 1 clustering."""
from __future__ import annotations

import re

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
