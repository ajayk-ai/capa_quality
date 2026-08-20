"""Starting phenomenon taxonomy, seeded into Stage 2's glossary before batch 1.

Without this, batch 1 starts from an empty glossary and the model has to
invent group_keys/wording for even the most common defect families (weld,
leak, foul, loose fastener...) from scratch — batch 2 might then invent a
slightly different name for the same thing, relying entirely on Stage 3
verification to reconcile it after the fact. Seeding real, already-used
category names up front means the *first* batch already reuses them instead
of guessing.

These 19 entries are mined from real `Standard Description` values in a
Bullmachine quality-events export (a ~90-row curated sample spanning welding,
hydraulic, electrical, fastener, and fitment defect families) — they are
NOT an official/complete company taxonomy document. Treat this as a starting
point: replace or extend it with your actual CAPA master category list if
one exists (`SEED_PHENOMENON_TAXONOMY` is the only thing to edit). Anything
that doesn't fit one of these still gets a new category invented for it —
seeding never blocks that, it only reduces cold-start reinvention of names
for defect types that recur constantly.
"""
from __future__ import annotations

import re


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


_SEED_STANDARD_DESCRIPTIONS = [
    "Component bent / distorted",
    "Component damaged",
    "Component foul / interference",
    "Component loose / free rotation",
    "Coolant / oil leak",
    "Electrical instrument / meter not working",
    "Excess gap / fitment",
    "Fastener / fitting not tightened",
    "Fastener damaged / broken",
    "Hydraulic oil leak",
    "Improper fitment / not seated properly",
    "Improper hose / harness routing",
    "Mounting hole offset / misaligned",
    "Paint defect / aesthetic issues",
    "Process / documentation note",
    "Spool / lever struck up",
    "Unable to assemble / fitment issue",
    "Weld defect / undercut / porosity",
    "Welding missing",
]

# group_key -> standard_description
SEED_PHENOMENON_TAXONOMY: dict[str, str] = {
    slugify(desc): desc for desc in _SEED_STANDARD_DESCRIPTIONS
}
