# CAPA Quality — Defect Standardizer

Manufacturing quality-event logs describe the same defect a hundred different
ways ("oil leakage at cylinder" / "cylinder leaking oil" / "oil seepage from
cylinder"). That makes Pareto analysis and CAPA prioritization unreliable —
you can't tell if something is a top recurring issue if it's split across
twenty different-looking rows.

This tool ingests a quality-events export (CSV/Excel) and tags every row with
a **two-level standardized defect classification**:

- **Standard Description** — the broad defect *type* (e.g. "Wrong weld
  position", "Hydraulic oil leak", "Excess gap / fitment")
- **Sub Phenomena** — the specific recurring issue: which component + the
  defect on it (e.g. "Oil tank flange nipple — wrong weld position"), so two
  different parts with the same broad defect type don't collapse into one
  bucket

Results are filterable and exportable from a local web UI.

## Quickstart

```bash
uv sync                                    # install dependencies
cp .env.example .env                       # then paste your key into .env
# GEMINI_API_KEY=...   (get one free at https://aistudio.google.com/apikey)

uv run streamlit run app.py
```

Open the URL Streamlit prints, upload a CSV/Excel file, pick the column that
holds the free-text defect description, and click **Run standardization**.

## What it does, in one paragraph

Stage 1 runs entirely offline: it normalizes text (strips embedded reference
codes, expands shop-floor abbreviations, collapses word variants like
leak/leaking/leakage) and clusters near-identical wording with TF-IDF +
cosine similarity. That collapses ~1,150 raw rows down to a few hundred
*candidate groups* before any LLM call happens. Stage 2 sends only those
candidate-group representatives to Gemini, in batches, with a running
glossary of groups it has already created — so it merges true duplicates the
offline stage missed (different wording, same phenomenon) and splits apart
anything the offline stage over-merged (same words, different part), while
staying consistent across batches. See [ARCHITECTURE.md](ARCHITECTURE.md) for
the full design and the reasoning behind it.

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI — upload, configure, run, filter, export |
| `defect_pipeline.py` | The hybrid pipeline: text normalization, TF-IDF clustering, Gemini standardization |
| `cluster_defects.py` | Stage-1-only CLI (no LLM, no network) — quick offline duplicate report on `data/QualityEvents (1).csv` |
| `data/` | Sample export + generated reports |
| `.env.example` | Template for the Gemini API key — copy to `.env` (gitignored) |

## Configuration

Set in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Override to use a different Gemini model |

In the app itself:

- **Stage-1 similarity threshold** (0.3–0.9) — higher means only near-identical
  wording pre-groups before Gemini ever sees it.
- **Gemini batch size** — how many candidate-group representatives go into
  each Gemini call.

## Running without an LLM

`uv run python cluster_defects.py` runs Stage 1 only against
`data/QualityEvents (1).csv` and writes `data/duplicate_defect_groups.xlsx` —
useful for a quick offline check or in an environment with no LLM access.

## Known limitations

- Stage 1 only catches paraphrases that still share vocabulary — a
  synonym-free rewrite of a description needs Stage 2 (or a better LLM
  prompt) to catch.
- Stage 2 quality depends on the model and on batch size: larger glossaries
  passed into later batches cost more input tokens; very large files may need
  a bigger `GEMINI_MODEL` context window.
- This was built and tested behind a network setup where only a handful of
  outbound hosts are reachable (see [ARCHITECTURE.md](ARCHITECTURE.md) for
  the workaround); if Gemini calls fail with a TLS/certificate error in your
  environment, check outbound HTTPS access to `generativelanguage.googleapis.com`.
