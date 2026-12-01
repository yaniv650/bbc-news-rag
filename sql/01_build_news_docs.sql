-- Stage 1: build the search-ready document table.
--
-- Why this table has to exist at all:
--   VECTOR_SEARCH refuses a nested column ("Nested column_to_search argument of
--   VECTOR_SEARCH is not supported"), and the source embedding lives at
--   bbc_news.body_embedding.result. Logical views and inline subqueries are
--   rejected too, so the vector must be lifted to a real top-level ARRAY<FLOAT64>
--   column in a real table.
--
-- Why the deduplication:
--   The source holds 6,675 rows but only ~2,127 distinct (title, body) pairs --
--   every article appears about three times. Without this, a top-8 search
--   returns roughly three unique stories.
--
-- Note: no embeddings are recomputed here. The vectors produced by the source
-- table's GENERATED ALWAYS AI.EMBED column are copied as-is, so this costs a
-- table scan and nothing else.

CREATE OR REPLACE TABLE `{project}.{rag_dataset}.{docs_table}`
CLUSTER BY doc_id AS
WITH ranked AS (
  SELECT
    TO_HEX(MD5(CONCAT(title, '|', body))) AS doc_id,
    title,
    body,
    body_embedding.result AS embedding,
    ROW_NUMBER() OVER (
      PARTITION BY TO_HEX(MD5(CONCAT(title, '|', body)))
    ) AS rn
  FROM `{project}.{source_table}`
  WHERE body IS NOT NULL
    AND title IS NOT NULL
    AND ARRAY_LENGTH(body_embedding.result) = 768
)
SELECT doc_id, title, body, LENGTH(body) AS body_len, embedding
FROM ranked
WHERE rn = 1;
