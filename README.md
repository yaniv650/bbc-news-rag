# BBC News RAG

Retrieval-augmented question answering over `yaniv-650-dev.ai_us.bbc_news`.

Everything runs inside BigQuery. Document vectors, the query vector, and the
answer generation all go through one cloud resource connection (`conn_3`), so
there is no second API key and no vector database to operate.

```
question
   |
   v  AI.EMBED (text-embedding-005, 768-dim)          [BigQuery]
query vector
   |
   v  VECTOR_SEARCH, cosine, top-k + distance cutoff  [BigQuery]
top articles
   |
   v  prompt assembly                                 [Python]
   v  AI.GENERATE (gemini-2.5-flash)                  [BigQuery]
cited answer
```

## Quick start

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS/Linux

cp .env.example .env
python scripts/setup_bigquery.py

python ask.py "Why did oil prices rise above \$50?" --show-sources
uvicorn api:app --reload     # web page on http://localhost:8000, API on /ask
```

Auth uses Application Default Credentials. `gcloud auth application-default
login` if the BigQuery client reports missing credentials.

## How it was built, and why

### 1. The source table already had embeddings

`ai_us.bbc_news` has three columns. `body_embedding` is not ordinary data -- it
is a `GENERATED ALWAYS` column that BigQuery maintains itself:

```sql
AI.EMBED(body,
         connection_id => "projects/yaniv-650-dev/locations/us/connections/conn_3",
         endpoint      => "text-embedding-005",
         task_type     => "CLASSIFICATION")
```

All 6,675 rows were already embedded to 768 dimensions with an empty `status`
(BigQuery's success signal). **This project recomputes no embeddings.** Adding
an embedding step would have cost money and produced identical vectors.

The column's `task_type` is `CLASSIFICATION`, so queries must be embedded with
`CLASSIFICATION` too. Embedding models project text differently per task type;
pairing a `RETRIEVAL_QUERY` question against `CLASSIFICATION` documents puts the
two in different subspaces and quietly degrades every result. This is the single
easiest thing to get wrong here, which is why `EMBED_TASK_TYPE` is an explicit
setting rather than a buried literal.

### 2. Why a second table exists

`VECTOR_SEARCH` cannot read the source embeddings where they live. Three
approaches were tried against the real table, and BigQuery rejected all three:

| Attempt | BigQuery's response |
|---|---|
| Search `'body_embedding.result'` directly | `Nested column_to_search argument of VECTOR_SEARCH is not supported.` |
| Search a view that flattens the struct | `Logical views are not supported yet.` |
| Search an inline subquery that flattens it | `Columns with functions or nested field expressions are not allowed in the 1st argument query.` |

So the vector has to be lifted into a real top-level `ARRAY<FLOAT64>` column in
a real table. That is what `sql/01_build_news_docs.sql` does, and it is the only
reason `bbc_rag.news_docs` exists.

### 3. Deduplication was not optional

The source holds 6,675 rows but only **2,127 distinct `(title, body)` pairs** --
roughly three copies of every article. Left alone, a top-8 search returns about
three unique stories, and the model sees the same text three times, which reads
to it as corroboration. The build step keeps one row per content hash, taking
2,127 rows into the search table.

### 4. No vector index, deliberately

BigQuery ANN indexes require at least 5,000 base rows; the deduplicated table
has 2,127. Brute-force cosine over 2,127 x 768 floats returns in about a second
and is *exact*, where an ANN index would only approximate. If the corpus grows
past 5,000 rows, add one:

```sql
CREATE VECTOR INDEX news_docs_idx ON `yaniv-650-dev.bbc_rag.news_docs`(embedding)
OPTIONS (index_type = 'IVF', distance_type = 'COSINE');
```

### 5. The distance cutoff is measured, not guessed

Cosine distance on this corpus, measured directly:

| Query | Nearest distance |
|---|---|
| "England rugby team Six Nations" | 0.213 |
| "interest rates and the economy" | ~0.21 |
| "recipe for chocolate cake baking" | 0.487 |

On-topic questions land near 0.21; questions the archive cannot answer bottom
out near 0.49. `MAX_DISTANCE=0.40` sits in that gap. Because `VECTOR_SEARCH`
always returns *something*, this cutoff is what separates "here is the answer"
from "the archive does not cover this" -- without it the model would be handed
cocoa-production articles and asked about cake. When nothing clears the cutoff
the pipeline returns a fixed message and **never calls the model at all**.

### 6. Generation

The prompt is assembled in Python (`rag/prompts.py`) and passed to
`AI.GENERATE` as a single query parameter, so prompt changes never touch SQL.
The system rules force citation of article numbers, forbid outside knowledge,
and require the model to say when the articles fall short. Temperature is 0.1 --
this is grounded summarisation, not creative writing.

`AI.GENERATE` reports model-side failures in its `status` field rather than by
raising, so `rag/pipeline.py` checks `status` explicitly; an unchecked
`.result` would silently be `None`.

### 7. The web page

`static/index.html` is one self-contained file -- no build step, no npm, no CDN
-- served straight from `GET /`. It posts to the same `/ask` the CLI uses, so
there is no second code path to keep in sync.

The page is built around the scoring, because that is what makes the answer
trustworthy. Every retrieved article shows a **meter**: its cosine distance
drawn against the active cutoff, so "how close was this, really?" is answered
at a glance rather than buried in a number. The `[1]`, `[2]` citations the
model emits are parsed into chips that jump to the article cited -- the number
is already the retrieval rank, so no mapping is needed.

Answer text is HTML-escaped before citations are linkified, so no model output
can inject markup. The distance values are printed beside every meter and a
table view is one click away, since the meter track deliberately sits below 3:1
contrast against the surface and must not be the only way to read a value.

## Layout

```
sql/01_build_news_docs.sql   dedupe + flatten vectors into a searchable table
sql/02_retrieve.sql          AI.EMBED the question + VECTOR_SEARCH
sql/03_generate.sql          AI.GENERATE the grounded answer
rag/config.py                env-driven settings, SQL loading
rag/prompts.py               system rules + context assembly
rag/pipeline.py              retrieve -> prompt -> generate
ask.py                       CLI
api.py                       FastAPI (/, /ask, /health)
static/index.html            web page: question box, answer, scored sources
scripts/setup_bigquery.py    one-time (re-runnable) setup
```

Identifiers are substituted into SQL by `str.format`; everything derived from
user input travels as a BigQuery query parameter, so a question cannot alter
the query.

## Tuning

| Setting | Default | Effect |
|---|---|---|
| `TOP_K` | 8 | More articles = broader answers, larger prompts |
| `MAX_DISTANCE` | 0.40 | Lower is stricter. Above ~0.50 lets in unrelated articles |
| `MAX_DOC_CHARS` | 4000 | Per-article truncation. Median article is ~1,900 chars, so most are untouched |
| `GEN_MODEL` | gemini-2.5-flash | Any Gemini endpoint the connection can reach |

## Operational notes

- **Refreshing.** `news_docs` is a point-in-time copy. When `bbc_news` gains
  rows, re-run `python scripts/setup_bigquery.py`. BigQuery populates the
  generated embedding column asynchronously, so new rows briefly have an empty
  `body_embedding.result`; the build filters those out rather than storing
  zero-length vectors, and they appear on the next rebuild.
- **Cost.** Retrieval scans the ~18 MB embedding column (~19 MB billed per
  question). Setup recomputes no embeddings. Generation is billed per
  `AI.GENERATE` call.
- **Corpus scope.** This is a fixed historical BBC snapshot, not a live feed.
  The prompt instructs the model to write in the past tense so answers are not
  presented as current news.
