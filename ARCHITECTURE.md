# Technical Architecture

## Problem

Free-text `Event Description` values in a quality-events export describe the
same physical defect in many different ways. Exact-match deduplication finds
nothing; what's needed is a way to recognize that two differently-worded rows
are the same phenomenon, roll them up for Pareto/CAPA prioritization, and
still be able to tell "same defect type, different part" apart from "same
part, same defect, different wording."

## Why not a single embedding/LLM pass over every row

Two things ruled that out for the reference environment this was built in
(both may not apply to yours — see "Portability" below):

1. **No reachable model host.** `huggingface.co` and `github.com` don't
   resolve at all from behind the network this was developed on; only PyPI
   (through a corporate proxy) and Google's `generativelanguage.googleapis.com`
   are reachable. That rules out downloading a local sentence-embedding model
   (`all-MiniLM-L6-v2` etc.) — Gemini's hosted API was the only LLM-quality
   option available.
2. **Cost/latency at row granularity.** Sending every one of ~1,150 rows to
   an LLM individually (or worse, doing pairwise LLM similarity checks,
   O(n²)) is slow and unnecessary — most rows are exact or near-exact
   duplicates of each other in wording, which a cheap offline method already
   catches.

The design is a **two-stage hybrid**: a fast, free, offline pass narrows
1,150 rows down to a few hundred *candidates*, and the LLM is spent only on
the part of the problem offline methods are bad at — recognizing that
differently-worded text describes the same thing (and, at a finer grain,
that same-worded text on different parts should *not* be the same thing).

## System schematic

Three runtime boundaries matter here: what runs in the browser, what runs as
a local Python process, and the one external network call (Gemini). Nothing
about the source data ever leaves the local process except the Stage-1
candidate-group representatives sent to Gemini.

```mermaid
flowchart LR
    subgraph Browser["Browser (client)"]
        UI[Streamlit UI<br/>upload · controls · tables · charts]
    end

    subgraph Local["Local machine — streamlit run app.py"]
        APP["app.py<br/>session state, filters, .xlsx export"]
        ENV[".env<br/>GEMINI_API_KEY / GEMINI_MODEL"]
        PIPE["defect_pipeline.py"]

        subgraph Stage1["Stage 1 — offline"]
            NORM["normalize()<br/>abbreviations, stemming, stopwords"]
            TFIDF["TfidfVectorizer + cosine_similarity<br/>(scikit-learn)"]
            UF["union-find clustering<br/>threshold-gated"]
        end

        subgraph Stage2["Stage 2 — LLM-assisted"]
            GLOSS[("in-memory glossary<br/>group_key / sub_group_key")]
            CLIENT["google-genai client<br/>+ truststore (TLS via OS trust store)"]
        end

        FILES[("data/*.csv, *.xlsx")]
    end

    subgraph External["External"]
        GEMINI["Gemini API<br/>generativelanguage.googleapis.com"]
    end

    UI <--> APP
    FILES --> APP
    APP --> PIPE
    ENV -.-> CLIENT
    PIPE --> NORM --> TFIDF --> UF
    UF -- "candidate-group representatives" --> CLIENT
    CLIENT -- "batch + glossary" --> GEMINI
    GEMINI -- "JSON: group_key, sub_group_key, ..." --> CLIENT
    CLIENT --> GLOSS
    GLOSS -. "carried into next batch" .-> CLIENT
    CLIENT -- "standardized tags" --> PIPE
    PIPE -- "annotated DataFrame" --> APP
    APP -- "download .xlsx" --> UI
```

## Pipeline

```mermaid
flowchart TD
    A[Uploaded CSV/Excel] --> B[normalize text]
    B --> C[TF-IDF vectorize 1,2-gram]
    C --> D[cosine similarity matrix]
    D --> E[union-find clustering<br/>threshold, default 0.55]
    E --> F[one representative<br/>per candidate group]
    F --> G[Gemini batch 1<br/>+ empty glossary]
    G --> H[Gemini batch 2<br/>+ glossary from batch 1]
    H --> I[Gemini batch N<br/>+ glossary from batches 1..N-1]
    I --> J[group_key / standard_description<br/>sub_group_key / sub_phenomenon<br/>per representative]
    J --> K[broadcast back to every row<br/>via its candidate-group id]
    K --> L[annotated DataFrame:<br/>+Standard Description +Sub Phenomena<br/>+Defect Group Key +Sub Phenomenon Key]
    L --> M[Streamlit: Pareto charts,<br/>drill-down, filters, .xlsx export]
```

### Stage 1 — offline candidate clustering (`defect_pipeline.py`)

1. `normalize(text)`
   - strips embedded CAPA reference codes (`(CE-IC-208552026)`)
   - lowercases, strips punctuation
   - expands a fixed abbreviation table (`cyl → cylinder`, `hyd → hydraulic`,
     `assy → assembly`, `bho → backhoe`, `rh/lh → right/left hand`, …)
   - collapses word-form variants via a manual stem table
     (`leaking/leakage/seeping → leak`, `welded/welding → weld`,
     `cracked/cracking → crack`, …) — a hand-picked list rather than a
     general stemmer, because a general stemmer (Porter etc.) mangles
     domain terms unpredictably and this vocabulary is small and stable
   - drops a small stopword list
2. `TfidfVectorizer(ngram_range=(1,2))` over the normalized text, then
   `cosine_similarity` for a full pairwise matrix.
3. Union-find: any pair at or above `threshold` (default `0.55`, adjustable
   in the UI) gets merged into the same candidate group.
4. `pick_representative` — the shortest member string stands in for the
   whole group when talking to the LLM (cheaper, and short descriptions tend
   to be the cleanest-worded member).

This stage is O(n²) in the number of rows for the similarity matrix, which
is fine at low thousands of rows; it would need blocking/ANN (e.g. a min-hash
prefilter) before that becomes a bottleneck at tens of thousands of rows.

**Why this stage exists at all, rather than sending every row straight to
the LLM:** it's free, instant, and already resolves the large majority of
duplication (in the reference dataset, 1,148 described rows collapsed to 745
candidate groups before Gemini was involved) — so the expensive stage only
ever sees a few hundred items, not a few thousand.

### Stage 2 — LLM standardization (`llm_standardize` in `defect_pipeline.py`)

Candidate-group representatives are sent to Gemini in batches (default 100
per call, configurable). Each call includes:

- a system prompt defining the two-level classification task and its rules
  (see below)
- the **glossary of every group already created in earlier batches** — both
  phenomenon-level (`group_key → standard_description`) and sub-phenomenon
  level (`sub_group_key → (parent group_key, sub_phenomenon)`)
- the new batch's items, indexed

The model returns strict JSON (`response_mime_type: application/json`,
`temperature: 0`), one object per input item:

```json
{
  "index": 0,
  "group_key": "wrong_weld_position",
  "standard_description": "Wrong weld position",
  "sub_group_key": "oil_tank_flange_nipple_weld",
  "sub_phenomenon": "Oil tank flange nipple — wrong weld position"
}
```

After each batch, both glossaries are updated in-process and threaded into
the next batch's prompt — this is what keeps `group_key`/`sub_group_key`
naming consistent across batches instead of the model inventing near-duplicate
keys for the same concept in batch 3 that it already named differently in
batch 1.

**Two-level design.** An earlier single-level version asked the model for
just one `standard_description` per group. In practice the model (correctly,
by its own instructions) merged different *components* that shared the same
defect type — "wrong weld position" ended up covering camera mount brackets,
engine mounts, and oil tank flange nipples alike, which is too coarse for
root-cause work even though it's a fine Pareto category. The fix was to make
the classification explicitly two-level in the prompt and schema:

- **Phenomenon** (`group_key`/`standard_description`) — reuse across
  components; this is the axis for a high-level "what kind of defect is most
  common" view.
- **Sub-phenomenon** (`sub_group_key`/`sub_phenomenon`) — component-scoped;
  two items only share a sub-phenomenon if they're the same defect on the
  same part. This is the axis for "which specific recurring issue needs a
  CAPA."

Both are produced in the same call (not two separate passes) so the model
has the full context to decide the phenomenon and its narrower sub-bucket
together, and so a sub-phenomenon's parent phenomenon is always coherent by
construction — it's never a separate reconciliation step.

**Mapping back to rows.** The Gemini call only ever sees Stage-1
*representatives*, one per candidate group. Its output for a representative
is broadcast to every row that Stage 1 put in that candidate group. This is
the mechanism that keeps LLM calls bounded by the number of candidate groups
(hundreds), not the number of rows (thousands).

### Column schema added to the output

Inserted immediately after the source text column (not appended at the end,
so it reads naturally beside the raw description):

| Column | Level | Example |
|---|---|---|
| `Standard Description` | phenomenon (broad) | `Wrong weld position` |
| `Sub Phenomena` | sub-phenomenon (specific) | `Oil tank flange nipple — wrong weld position` |
| `Defect Group Key` | phenomenon, machine-readable | `wrong_weld_position` |
| `Sub Phenomenon Key` | sub-phenomenon, machine-readable | `oil_tank_flange_nipple_weld` |

The `*_Key` columns exist so downstream tooling (a BI dashboard, a second
pipeline run appending to a growing dataset) has a stable join key that
doesn't break if the human-readable description text is later edited.

## Environment / networking notes

`generativelanguage.googleapis.com` was reachable from the reference
environment but failed default certificate verification (a corporate MITM
proxy presents its own CA, which isn't in Python's default trust store — the
same symptom `pip`/`uv` hit against `pypi.org` until run with
`--native-tls`). The fix applied in `defect_pipeline.py` is the
[`truststore`](https://pypi.org/project/truststore/) package, which patches
`ssl.SSLContext` to pull from the OS trust store instead of `certifi`'s
bundled one:

```python
import truststore
truststore.inject_into_ssl()
```

This runs once, inside `llm_standardize`, before the `google-genai` client is
constructed. **If you're not behind a proxy that MITMs TLS, this is a no-op**
— the OS trust store still validates real Google certificates correctly.

## Streamlit app (`app.py`)

Thin presentation layer over `defect_pipeline.run_hybrid_pipeline`:

- file upload (CSV/XLSX) → column picker for the text field (defaults to
  `Event Description` when present, otherwise the first column) → threshold
  and batch-size controls → run button (disabled until `GEMINI_API_KEY` is
  set)
- results: row/phenomenon/sub-phenomenon counts, a phenomenon-level Pareto
  chart + table, a drill-down selector that filters the sub-phenomena Pareto
  to one chosen phenomenon, multi-column filtering (`Standard Description`,
  `Sub Phenomena`, plus any other low-cardinality column in the source file),
  and an `.xlsx` export with three sheets (tagged rows, phenomenon Pareto,
  sub-phenomenon Pareto)
- state is held in `st.session_state.result_df` so filtering/exporting
  doesn't re-run the (paid, rate-limited) Gemini call on every UI interaction

## Extensibility / things to revisit

- **Blocking for scale.** Past roughly 5,000–10,000 rows, the Stage-1
  pairwise cosine matrix and the O(n²) union-find loop become the
  bottleneck before Gemini calls do. A min-hash or sparse-neighbor
  prefilter would keep it near-linear.
- **Model-agnostic Stage 2.** `llm_standardize` is Gemini-specific
  (`google-genai` client, `response_mime_type`). The prompt and glossary
  mechanism are provider-agnostic; swapping providers means replacing the
  client call, not the surrounding logic.
- **Confidence signal.** Stage 1's cosine similarity score is currently
  discarded once Gemini groups things; surfacing it (e.g. flag rows where
  the classical and LLM groupings disagree) would help a human reviewer
  triage the cases most likely to be mis-grouped.
- **Persisted glossary.** The phenomenon/sub-phenomenon glossary is rebuilt
  from scratch on every run. Persisting it (e.g. to a small JSON/SQLite file)
  would let a second upload reuse and extend the same taxonomy instead of
  potentially naming the same phenomenon differently across separate runs.
