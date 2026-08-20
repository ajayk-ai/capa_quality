# Technical Architecture

## Problem

Free-text `Event Description` values in a quality-events export describe the
same physical defect in many different ways. Exact-match deduplication finds
nothing; what's needed is a way to recognize that two differently-worded rows
are the same phenomenon, roll them up for Pareto/CAPA prioritization, and
still be able to tell "same defect type, different part" apart from "same
part, same defect, different wording."

## Why not a single embedding/LLM pass over every row

Two things ruled out sending every row straight to an LLM for the reference
environment this was built in:

1. **No reachable *local* model host.** `huggingface.co` and `github.com`
   don't resolve at all from behind the network this was developed on; only
   PyPI (through a corporate proxy) and Google's
   `generativelanguage.googleapis.com` are reachable. That rules out
   downloading a local sentence-embedding model (`all-MiniLM-L6-v2` etc.) —
   but Gemini's own hosted embedding API (`gemini-embedding-001`) *is*
   reachable, and Stage 1b now uses it (see below) precisely because it
   doesn't require a local model download, only an API call identical in
   shape to the Stage 2 classification calls already in use.
2. **Cost/latency at row granularity.** Sending every one of ~1,150 rows to
   an LLM individually (or worse, doing pairwise LLM similarity checks,
   O(n²)) is slow and unnecessary — most rows are exact or near-exact
   duplicates of each other in wording, which a cheap offline method already
   catches.

The design is a **multi-stage hybrid**: a fast, free, offline pass narrows
1,150 rows down to a few hundred *candidates*; a cheap embedding pass flags
candidates that look related despite sharing no vocabulary; and the LLM is
spent on the part of the problem neither offline method can do reliably —
judging, with full context, whether two differently-worded groups are really
the same phenomenon (and, at a finer grain, that same-worded text on
different parts should *not* be the same thing).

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

    subgraph Local["Local machine — streamlit run ui/app.py"]
        APP["ui/app.py + ui/<br/>session state, filters, .xlsx export, CSS theme"]
        ENV[".env<br/>GEMINI_API_KEY / GEMINI_MODEL"]
        PIPE["capa_quality/pipeline.py"]

        subgraph Stage1["Stage 1 — offline"]
            NORM["text_utils.normalize()<br/>abbreviations, stemming, stopwords"]
            TFIDF["clustering.classical_cluster()<br/>TfidfVectorizer + cosine_similarity"]
            UF["union-find clustering<br/>threshold-gated"]
        end

        subgraph Stage2["Stage 2 — LLM-assisted"]
            GLOSS[("in-memory glossary<br/>group_key / sub_group_key")]
            CLIENT["llm_chains.py<br/>LangChain ChatGoogleGenerativeAI<br/>+ truststore (TLS via OS trust store)"]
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
    D --> E[union-find clustering<br/>threshold, default 0.55<br/>every row gets a group, incl. singletons]
    E --> F[one representative<br/>per candidate group]
    F --> F2[Stage 1b: embed each representative<br/>find nearest OTHER representative]
    F2 --> G["Gemini batch 1<br/>+ empty glossary<br/>+ embedding hints (advisory only)"]
    G --> H[Gemini batch 2<br/>+ glossary from batch 1]
    H --> I[Gemini batch N<br/>+ glossary from batches 1..N-1<br/>primary model, escalating fallback chain on error]
    I --> J[group_key / phenomenon_group<br/>sub_group_key / sub_phenomenon_group<br/>per representative]
    J --> J2[Stage 3: verification pass<br/>stronger model audits full glossary<br/>for cross-batch duplicate group_keys]
    J2 --> K[broadcast back to every row<br/>via its candidate-group id]
    K --> L[annotated DataFrame:<br/>+Phenomenon Group +Sub Phenomenon Group<br/>+Phenomenon Group Key +Sub Phenomenon Group Key]
    L --> M[Streamlit: Pareto charts,<br/>drill-down, filters, .xlsx export]
```

### Package layout

```
capa_quality/            # pure pipeline logic — no Streamlit, no UI concerns
    config.py               # Settings (pydantic-settings) — single source of truth for env vars
    text_utils.py            # normalize() + abbreviation/stem/stopword tables
    clustering.py             # Stage 1: classical_cluster(), pick_representative()
    embeddings.py              # Stage 1b: embed_texts(), compute_embedding_neighbors()
    schemas.py                  # Pydantic structured-output schemas (ClassifiedItem, KeyMerge, ...)
    prompts.py                   # CLASSIFY_SYSTEM_PROMPT, VERIFY_SYSTEM_PROMPT
    llm_chains.py                 # Stage 2 + Stage 3: LangChain chains, llm_standardize(), verify_glossary()
    pipeline.py                    # run_hybrid_pipeline() — orchestrates 1 → 1b → 2 → 3
    cli.py                         # Stage-1-only CLI (no LLM, no network) — capa-quality-cli console script
ui/                       # the Streamlit app + its presentation layer
    app.py                    # Streamlit entry point — wires sidebar controls to run_hybrid_pipeline()
    assets/style.css          # theme (no external CDN — corporate network is locked down)
    components.py              # inject_css(), render_hero(), section_title(), callout()
```

`capa_quality/` has no Streamlit import anywhere in it — the pipeline is fully
usable from a plain script or notebook (`from capa_quality import
run_hybrid_pipeline`), which is what `capa_quality/cli.py` and the smoke tests
do.

### Stage 1 — offline candidate clustering (`capa_quality/clustering.py`)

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
   in the UI) gets merged into the same candidate group. The union-find is
   built over *every* row from the start (not just rows with non-empty
   normalized text), so a row that normalizes to nothing — pure reference
   code, pure stopwords — still gets its own singleton group instead of a
   `None` group id that crashes the downstream mapping step.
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

### Stage 1b — embedding hints, not auto-merge (`compute_embedding_neighbors`)

Each Stage-1 representative is embedded once (`gemini-embedding-001`,
`task_type=CLUSTERING`, truncated to 768 dims) and matched to its single
most-similar *other* representative.

**This does not merge groups.** An earlier version of this stage did merge
groups whose representatives crossed a flat cosine-similarity threshold,
union-find style, on the theory that it would catch synonym-free paraphrases
TF-IDF structurally can't see. Measured against this project's actual defect
text, that's unsafe at any threshold:

| | cosine similarity |
|---|---|
| Two **unrelated** defects, different components (noise floor — just shared domain vocabulary like "Cabin", "welding", "foul") | ~0.63 – 0.85 |
| Two **genuine duplicates** ("Speedometer not working" / "Speedo meter not working") | ~0.99 |
| Two **same-category, different-component** issues (arguably should stay separate sub-phenomena) | ~0.90 – 0.97 |

There is no clean gap between "unrelated" and "duplicate" — and because
union-find merges are *transitive* (A~B and B~C forces A~C even if A and C
never scored high directly), a threshold anywhere in the dense 0.75–0.90
region chain-merges the whole file into one or two meaningless groups within
a single hop. At threshold 0.78 on a 39-group sample, this collapsed to 2
groups; the LLM downstream correctly (from its perspective) tagged the
resulting one-representative-stands-for-everything group as "invalid/unclear
description," since the single representative string it saw no longer meant
anything.

So Stage 1b only ever *suggests*: if representative A's best match B (at or
above `EMBEDDING_SIMILARITY_THRESHOLD`, default `0.90`) has already been
classified in an earlier batch, A's prompt line gets an appended note —
`[embedding hint: 0.93 similar to existing group 'hydraulic_oil_leak' (...)]`
— and the system prompt tells the model explicitly to treat it as a lead to
verify with its own two-level judgment, not a merge directive. This is what
let the pipeline correctly group "Hydraulic fluid seeping from the ram" with
"Oil dripping continuously out of the actuator" under one phenomenon (zero
shared vocabulary — the exact case Stage 1 can't catch) without the false
merges a hard threshold produces.

### Stage 2 — LLM standardization (`llm_standardize` in `capa_quality/llm_chains.py`)

Candidate-group representatives are sent to Gemini in batches (default 100
per call, configurable). Each call includes:

- a system prompt defining the two-level classification task and its rules
  (see below)
- the **glossary of every group already created in earlier batches** — both
  phenomenon-level (`group_key → phenomenon_group`) and sub-phenomenon
  level (`sub_group_key → (parent group_key, sub_phenomenon_group)`)
- the new batch's items, indexed, with any Stage 1b embedding hint appended

**Taxonomy seeding.** Batch 1's phenomenon glossary doesn't start empty —
`capa_quality/taxonomy.py`'s `SEED_PHENOMENON_TAXONOMY` (real category names
mined from a Bullmachine quality export) is loaded into it first, so the
model reuses real, already-in-use category names from the very first call
instead of inventing its own wording for common defect types cold. This is
seeding, not a constraint: the prompt explicitly tells the model to name
something plainly from the file's own text whenever it doesn't fit a seeded
category, so it stays dynamic across genuinely different product lines or
description styles. Toggle with `SEED_TAXONOMY` in `.env`; edit
`capa_quality/taxonomy.py` directly to swap in a real CAPA master list.

Output is constrained with a Pydantic `response_schema` — via LangChain's
`ChatGoogleGenerativeAI.with_structured_output(ClassificationBatch)`, where
`ClassificationBatch.items: list[ClassifiedItem]` — rather than parsed from
free-form JSON text, so a malformed field can't slip through as a plain
`dict` lookup failure. Each item's `index` is additionally bounds- and
duplicate-checked against the batch before being trusted — an out-of-range or
repeated index is dropped with a warning instead of corrupting another item's
slot or raising an uncaught `IndexError`.

Calls run against a **primary/fallback model chain**
(`GEMINI_MODEL` then `GEMINI_FALLBACK_MODELS`, escalating in capability by
default), built with LangChain's composable `Runnable` primitives:

```python
chains = [ChatGoogleGenerativeAI(model=m, max_retries=3).with_structured_output(ClassificationBatch)
          for m in models]
chain = chains[0].with_fallbacks(chains[1:])
```

Each model gets its own internal retry budget (`max_retries`, backed by
LangChain's Google integration retrying transient/5xx/429 errors with
backoff) before `with_fallbacks` escalates to the next, stronger model in the
chain. If every model in the chain fails for a batch, that batch's items fall
back to an "ungrouped" placeholder (their own representative text) and the
run continues — a single bad batch no longer discards every already-completed
batch's results.

```json
{
  "index": 0,
  "group_key": "wrong_weld_position",
  "phenomenon_group": "Wrong weld position",
  "sub_group_key": "oil_tank_flange_nipple_weld",
  "sub_phenomenon_group": "Oil tank flange nipple — wrong weld position"
}
```

After each batch, both glossaries are updated in-process and threaded into
the next batch's prompt — this is what keeps `group_key`/`sub_group_key`
naming consistent across batches instead of the model inventing near-duplicate
keys for the same concept in batch 3 that it already named differently in
batch 1. Stage 3 below is the backstop for when this still happens.

**Two-level design.** An earlier single-level version asked the model for
just one `phenomenon_group` per group. In practice the model (correctly,
by its own instructions) merged different *components* that shared the same
defect type — "wrong weld position" ended up covering camera mount brackets,
engine mounts, and oil tank flange nipples alike, which is too coarse for
root-cause work even though it's a fine Pareto category. The fix was to make
the classification explicitly two-level in the prompt and schema:

- **Phenomenon** (`group_key`/`phenomenon_group`) — reuse across
  components; this is the axis for a high-level "what kind of defect is most
  common" view.
- **Sub-phenomenon** (`sub_group_key`/`sub_phenomenon_group`) — component-scoped;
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

### Stage 3 — glossary verification pass (`verify_glossary`)

Once every batch is done, the run has produced some number of distinct
`group_key → phenomenon_group` pairs — potentially with duplicates,
because Stage 2's glossary is only ever the *prefix* seen so far: batch 5 has
no way to know batch 40 independently invented a differently-worded key for
the same phenomenon. Stage 3 makes one more call — over the compact list of
distinct keys, not the raw rows, so it stays cheap regardless of file size —
asking a stronger model (`GEMINI_VERIFY_MODEL`, default `gemini-pro-latest`)
to flag which keys are true duplicates of another key already in the list.
Approved merges are applied by remapping `group_key`/`phenomenon_group`
across every affected row; a failed verification call just leaves the
unverified glossary in place rather than failing the run (`ENABLE_VERIFICATION`
toggles it off entirely). It's currently scoped to the phenomenon level only
— sub-phenomenon keys are typically far more numerous, so an equivalent pass
there would need its own batching rather than one flat call.

### Column schema added to the output

Inserted immediately after the source text column (not appended at the end,
so it reads naturally beside the raw description):

| Column | Level | Example |
|---|---|---|
| `Phenomenon Group` | phenomenon (broad) | `Wrong weld position` |
| `Sub Phenomenon Group` | sub-phenomenon (specific) | `Oil tank flange nipple — wrong weld position` |
| `Phenomenon Group Key` | phenomenon, machine-readable | `wrong_weld_position` |
| `Sub Phenomenon Group Key` | sub-phenomenon, machine-readable | `oil_tank_flange_nipple_weld` |

The `*_Key` columns exist so downstream tooling (a BI dashboard, a second
pipeline run appending to a growing dataset) has a stable join key that
doesn't break if the human-readable description text is later edited.

## Environment / networking notes

`generativelanguage.googleapis.com` was reachable from the reference
environment but failed default certificate verification (a corporate MITM
proxy presents its own CA, which isn't in Python's default trust store — the
same symptom `pip`/`uv` hit against `pypi.org` until run with
`--native-tls`). The fix, applied in `capa_quality/embeddings.py` and
`capa_quality/llm_chains.py`, is the
[`truststore`](https://pypi.org/project/truststore/) package, which patches
`ssl.SSLContext` to pull from the OS trust store instead of `certifi`'s
bundled one:

```python
import truststore
truststore.inject_into_ssl()
```

This runs once per call site, before the LangChain Google client is
constructed. Because `truststore` patches the standard-library `ssl` module
itself (not a specific HTTP client), it transparently covers whatever
transport LangChain's Google integration uses underneath. **If you're not
behind a proxy that MITMs TLS, this is a no-op** — the OS trust store still
validates real Google certificates correctly.

## Streamlit app (`ui/app.py`)

`ui/app.py` is a thin presentation layer over `capa_quality.run_hybrid_pipeline`;
`ui/` holds the app and everything about *how it looks*:

- `ui/assets/style.css` — a self-contained theme (CSS variables, hero banner,
  card sections, restyled native Streamlit widgets). No external font/CDN
  requests — this runs behind the same locked-down corporate network
  described above, so everything is a system font stack + inline CSS.
- `ui/components.py` — `inject_css()` loads and injects that stylesheet once
  per page load; `render_hero()`, `section_title()`, and `callout()` are thin
  `st.markdown(..., unsafe_allow_html=True)` wrappers around small HTML
  snippets. All *interactive* state (widgets, session state, callbacks) stays
  in native Streamlit calls in `ui/app.py` — the HTML layer never owns state.

Flow: sidebar configuration (models, thresholds, Stage toggles, all defaulted
from `capa_quality.config.Settings`) → file upload (CSV/XLSX) → column picker
for the text field (defaults to `Event Description` when present, otherwise
the first column) → run button (disabled until `GEMINI_API_KEY` is set) →
results: row/phenomenon/sub-phenomenon count metrics, a phenomenon-level
Pareto chart + table, a drill-down selector that filters the sub-phenomena
Pareto to one chosen phenomenon, multi-column filtering (`Phenomenon
Group`, `Sub Phenomenon Group`, plus any other low-cardinality column in the
source file), and an `.xlsx` export with three sheets (tagged rows,
phenomenon Pareto, sub-phenomenon Pareto). State is held in
`st.session_state.result_df` so filtering/exporting doesn't re-run the (paid,
rate-limited) Gemini call on every UI interaction.

## Extensibility / things to revisit

- **Blocking for scale.** Past roughly 5,000–10,000 rows, the Stage-1
  pairwise cosine matrix and the O(n²) union-find loop become the
  bottleneck before Gemini calls do. A min-hash or sparse-neighbor
  prefilter would keep it near-linear. (Stage 1b's embedding step is O(n)
  calls but still does an O(n²) similarity matrix over representatives —
  fine at the current hundreds-of-groups scale, same caveat applies if that
  grows into the thousands.)
- **Model-agnostic Stage 2, mostly.** `llm_standardize`/`verify_glossary`
  (`capa_quality/llm_chains.py`) go through LangChain's `ChatGoogleGenerativeAI`
  + `with_structured_output`/`with_fallbacks`, so swapping in another LangChain
  chat-model integration (Anthropic, OpenAI, ...) means changing
  `_build_chat_model` to construct a different `Runnable`, not touching the
  batching/glossary/hint logic around it. `embed_texts`
  (`capa_quality/embeddings.py`) still assumes a Google-shaped
  `task_type`/`output_dimensionality` embeddings API, so an embedding-provider
  swap is a slightly bigger change.
- **Confidence signal.** Stage 1's cosine similarity score is currently
  discarded once Gemini groups things; surfacing it (e.g. flag rows where
  the classical and LLM groupings disagree) would help a human reviewer
  triage the cases most likely to be mis-grouped. Stage 1b's embedding
  neighbor score is a second such signal, also currently discarded after
  the prompt hint is built — both could be exported as a per-row
  "confidence" column instead.
- **Sub-phenomenon verification.** Stage 3 only audits phenomenon-level
  (`group_key`) duplicates; the sub-phenomenon glossary can accumulate the
  same cross-batch drift and currently has no equivalent check (see Stage 3
  above for why it was scoped out — volume, not difficulty).
- **Persisted glossary.** The phenomenon/sub-phenomenon glossary is rebuilt
  from scratch on every run. Persisting it (e.g. to a small JSON/SQLite file)
  would let a second upload reuse and extend the same taxonomy instead of
  potentially naming the same phenomenon differently across separate runs —
  this is also what Stage 3's verification pass partially compensates for
  today, run-by-run rather than across runs.
- **Unbounded glossary text in the prompt.** The full glossary is included
  in every batch's prompt without truncation or summarization; on a file
  large enough to produce thousands of distinct phenomenon/sub-phenomenon
  keys, later batches' prompts (and cost) grow with every batch. Not an
  issue at the hundreds-of-groups scale this was built for, but worth
  revisiting (e.g. summarizing or capping the glossary shown) before using
  this on a much larger dataset.
