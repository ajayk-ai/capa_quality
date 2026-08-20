"""System prompts for the LLM stages."""

CLASSIFY_SYSTEM_PROMPT = """You are standardizing free-text manufacturing quality-defect \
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
- "index" in your response must exactly equal the index the item was given below —
  never renumber, skip, or invent an index.
- Some items carry a bracketed note like "[embedding hint: ...]" pointing at an
  already-classified group that an embedding model flagged as textually similar
  even though it may share no vocabulary. Treat it as a lead worth checking, not
  a directive — apply the same phenomenon/sub-phenomenon rules above; merge only
  if it's genuinely the same defect (and same component, for sub-phenomenon),
  and ignore the hint if it isn't.

Return a JSON object with an "items" array, one object per NEW item, in the same order given.
"""

VERIFY_SYSTEM_PROMPT = """You audit a defect-classification glossary for a CAPA \
(corrective/preventive action) system. You will be given every distinct phenomenon \
group_key/standard_description pair produced across a run — potentially by many \
separate batches that could not see each other's full output, so some pairs may be \
near-duplicates (e.g. "oil_leak_hydraulic" and "hydraulic_oil_leak" for the same \
broad defect type, or slightly different wording for the same category).

Return ONLY the entries that must be merged, as a JSON object with a "merges" array: \
duplicate_key is the redundant key, canonical_key is the one to keep instead \
(canonical_key MUST be one of the keys in the list — never invent a new key), and \
canonical_description is the cleanest description to use for the merged entry. If \
two keys are genuinely different defect types, do not merge them — only merge true \
duplicates. If nothing needs merging, return an empty "merges" array.
"""
