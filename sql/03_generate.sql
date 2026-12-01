-- Stage 3: generation.
--
-- The prompt (question + numbered article context) is assembled in Python and
-- passed as a single parameter, so prompt engineering never requires editing
-- SQL. AI.GENERATE runs Gemini through the same cloud resource connection that
-- serves AI.EMBED, so no separate API key is involved.
--
-- temperature 0.1: this is grounded summarisation, not creative writing. Low
-- temperature keeps the model close to the retrieved text.
--
-- AI.GENERATE returns a STRUCT; .status is an empty string on success and
-- carries the error message otherwise, so it is selected and checked by caller.

SELECT
  g.result AS answer,
  g.status AS status
FROM (
  SELECT AI.GENERATE(
    @prompt,
    connection_id => '{connection}',
    endpoint      => '{gen_model}',
    model_params  => JSON '{{"generation_config": {{"temperature": 0.1, "max_output_tokens": 2048}}}}'
  ) AS g
);
