-- Stage 2: retrieval.
--
-- One statement does two things:
--   1. AI.EMBED turns the user's question into a 768-dim vector, using the SAME
--      endpoint and task_type the documents were embedded with. Mismatching
--      task_type puts the query in a different projection of the space and
--      silently degrades every result.
--   2. VECTOR_SEARCH scans the document vectors and returns the nearest ones.
--
-- distance_type COSINE: 0.0 is identical, 2.0 is opposite. Measured on this
-- corpus, on-topic questions land near 0.21 and off-topic ones near 0.49, which
-- is what makes the @max_distance cutoff meaningful.
--
-- There is no vector index: ANN indexes require >=5,000 base rows and this
-- table has ~2,127. Brute force over 2,127 x 768 floats is fast and, unlike an
-- approximate index, exact.

SELECT
  base.doc_id  AS doc_id,
  base.title   AS title,
  base.body    AS body,
  distance     AS distance
FROM VECTOR_SEARCH(
  TABLE `{project}.{rag_dataset}.{docs_table}`,
  'embedding',
  (
    SELECT AI.EMBED(
      @question,
      connection_id => '{connection}',
      endpoint      => '{embed_model}',
      task_type     => '{embed_task_type}'
    ).result AS qv
  ),
  query_column_to_search => 'qv',
  top_k                  => @top_k,
  distance_type          => 'COSINE'
)
WHERE distance <= @max_distance
ORDER BY distance;
