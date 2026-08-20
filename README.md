# CAPA Quality — Defect Standardizer

Manufacturing quality-event logs describe the same defect a hundred different
ways ("oil leakage at cylinder" / "cylinder leaking oil" / "oil seepage from
cylinder"). That makes Pareto analysis and CAPA prioritization unreliable —
you can't tell if something is a top recurring issue if it's split across
twenty different-looking rows.

This tool ingests a quality-events export (CSV/Excel) and tags every row with
a **two-level standardized defect classification**:

- **Phenomenon Group** — the broad defect *type* (e.g. "Wrong weld
  position", "Hydraulic oil leak", "Excess gap / fitment")
- **Sub Phenomenon Group** — the specific recurring issue: which component +
  the defect on it (e.g. "Oil tank flange nipple — wrong weld position"), so
  two different parts with the same broad defect type don't collapse into
  one bucket

Results are filterable and exportable from a local web UI.

## Quickstart

```bash
uv init                                    # scaffold the project (pyproject.toml)
uv venv                                    # create the virtual environment
uv sync                                    # install dependencies
cp .env.example .env                       # then paste your key into .env
# GEMINI_API_KEY=...   (get one free at https://aistudio.google.com/apikey)

uv run streamlit run ui/app.py
```

Open the URL Streamlit prints, upload a CSV/Excel file, pick the column that
holds the free-text defect description, and click **Run standardization**.

## What it does, in one paragraph

Stage 1 runs entirely offline: it normalizes text (strips embedded reference
codes, expands shop-floor abbreviations, collapses word variants like
leak/leaking/leakage) and clusters near-identical wording with TF-IDF +
cosine similarity. That collapses ~1,150 raw rows down to a few hundred
*candidate groups* before any LLM call happens. Stage 1b embeds those
candidates with Gemini and surfaces the nearest semantic match as an
advisory hint. Stage 2 sends the candidate-group representatives to Gemini
(via [LangChain](https://python.langchain.com/)'s `ChatGoogleGenerativeAI`,
with structured output and an automatic model-fallback chain), in batches,
with a running glossary of groups it has already created — so it merges true
duplicates the offline stage missed (different wording, same phenomenon) and
splits apart anything the offline stage over-merged (same words, different
part), while staying consistent across batches. Stage 3 makes one more call
to audit the whole run's glossary for cross-batch duplicates. See
[ARCHITECTURE.md](ARCHITECTURE.md) for the full design and the reasoning
behind it.

## Project layout

| Path | Purpose |
|---|---|
| `ui/app.py` | Streamlit UI — upload, configure, run, filter, export (`uv run streamlit run ui/app.py`) |
| `capa_quality/` | The hybrid pipeline package: text normalization, TF-IDF clustering, Gemini embeddings/classification (LangChain), config |
| `ui/` | Presentation layer — the app itself (`ui/app.py`), CSS theme (`ui/assets/style.css`), small HTML components (`ui/components.py`) |
| `capa_quality/cli.py` | Stage-1-only CLI (no LLM, no network) — quick offline duplicate report on `data/QualityEvents (1).csv` (`uv run capa-quality-cli`) |
| `data/` | Sample export + generated reports |
| `.env.example` | Template for the Gemini API key and model/UI settings — copy to `.env` (gitignored) |
| `deploy.bat` | Windows: installs deps and starts the app on the host/port set in `.env` — copy the project folder to another machine, edit its `.env`, run this |

## Configuration

Set in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-flash-latest` | Stage 2 primary classification model |
| `GEMINI_FALLBACK_MODELS` | `gemini-2.5-flash,gemini-pro-latest` | Comma-separated escalation chain tried if the primary model errors |
| `ENABLE_VERIFICATION` | `true` | Stage 3: one extra call auditing the full glossary for cross-batch duplicate phenomenon keys |
| `GEMINI_VERIFY_MODEL` | `gemini-pro-latest` | Model used for the Stage 3 verification pass |
| `ENABLE_EMBEDDINGS` | `true` | Stage 1b: advisory embedding hints for paraphrases with no shared vocabulary |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model for Stage 1b |
| `EMBEDDING_SIMILARITY_THRESHOLD` | `0.90` | Cosine-similarity floor for surfacing a Stage 1b hint (see ARCHITECTURE.md — this text's noise floor sits around 0.6–0.85) |
| `APP_HOST` | `0.0.0.0` | IP the Streamlit server binds to (`0.0.0.0` = reachable from other machines on the network, `127.0.0.1` = local only) |
| `APP_PORT` | `8501` | Port the Streamlit server listens on |

All model settings are also overridable per-run from the "Advanced: models & accuracy" panel in the app.

In the app itself:

- **Stage-1 similarity threshold** (0.3–0.9) — higher means only near-identical
  wording pre-groups before Gemini ever sees it.
- **Gemini batch size** — how many candidate-group representatives go into
  each Gemini call.

## Running without an LLM

`uv run capa-quality-cli` runs Stage 1 only against
`data/QualityEvents (1).csv` and writes `data/duplicate_defect_groups.xlsx` —
useful for a quick offline check or in an environment with no LLM access.

## Known limitations

- Stage 2 quality depends on the model and on batch size: larger glossaries
  passed into later batches cost more input tokens; very large files may need
  a bigger `GEMINI_MODEL` context window.
- Stage 1b's embedding hints are advisory, not authoritative — the model can
  (and sometimes should) ignore one. It exists because, empirically, a hard
  auto-merge on this domain's short technical phrases is unsafe at any
  threshold (see ARCHITECTURE.md).
- This was built and tested behind a network setup where only a handful of
  outbound hosts are reachable (see [ARCHITECTURE.md](ARCHITECTURE.md) for
  the workaround); if Gemini calls fail with a TLS/certificate error in your
  environment, check outbound HTTPS access to `generativelanguage.googleapis.com`.
