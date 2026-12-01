"""The RAG pipeline: retrieve from BigQuery, then generate with Gemini.

Both stages run as BigQuery jobs. Nothing leaves the warehouse: the document
vectors, the query vector and the generation call all execute through the same
cloud resource connection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from google.cloud import bigquery

from .config import Settings, settings
from .prompts import build_prompt

log = logging.getLogger(__name__)

NO_CONTEXT_MESSAGE = (
    "No articles in the BBC archive were close enough to this question "
    "to answer it. Try rephrasing, or raise max_distance."
)


@dataclass
class Source:
    """One retrieved article, as cited in the answer."""

    rank: int
    doc_id: str
    title: str
    distance: float
    snippet: str


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    bytes_billed: int = 0


@lru_cache(maxsize=1)
def get_client(project: str, location: str) -> bigquery.Client:
    return bigquery.Client(project=project, location=location)


class RagPipeline:
    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.client = get_client(self.cfg.project, self.cfg.location)
        self._bytes_billed = 0

    def _run(self, sql: str, params: list[Any]) -> list[dict]:
        job = self.client.query(
            sql,
            job_config=bigquery.QueryJobConfig(query_parameters=params),
            location=self.cfg.location,
        )
        rows = [dict(r) for r in job.result()]
        self._bytes_billed += job.total_bytes_billed or 0
        return rows

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> list[dict]:
        """Embed the question and return the nearest articles, best first."""
        top_k = top_k if top_k is not None else self.cfg.top_k
        max_distance = (
            max_distance if max_distance is not None else self.cfg.max_distance
        )
        params = [
            bigquery.ScalarQueryParameter("question", "STRING", question),
            bigquery.ScalarQueryParameter("top_k", "INT64", top_k),
            bigquery.ScalarQueryParameter("max_distance", "FLOAT64", max_distance),
        ]
        return self._run(self.cfg.load_sql("02_retrieve.sql"), params)

    def generate(self, prompt: str) -> str:
        """Run the prompt through Gemini via AI.GENERATE."""
        params = [bigquery.ScalarQueryParameter("prompt", "STRING", prompt)]
        rows = self._run(self.cfg.load_sql("03_generate.sql"), params)
        if not rows:
            raise RuntimeError("AI.GENERATE returned no rows")

        # AI.GENERATE reports model-side failures in .status rather than by
        # raising, so an unchecked .result would silently be None.
        status = rows[0].get("status") or ""
        if status:
            raise RuntimeError(f"AI.GENERATE failed: {status}")

        answer = rows[0].get("answer")
        if not answer:
            raise RuntimeError("AI.GENERATE returned an empty answer")
        return answer.strip()

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> Answer:
        """Full pipeline: retrieve -> build prompt -> generate."""
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        self._bytes_billed = 0
        hits = self.retrieve(question, top_k=top_k, max_distance=max_distance)
        log.info("retrieved %d articles for %r", len(hits), question)

        sources = [
            Source(
                rank=i,
                doc_id=h["doc_id"],
                title=h["title"],
                distance=round(float(h["distance"]), 4),
                snippet=h["body"][:240].replace("\n", " ").strip() + "...",
            )
            for i, h in enumerate(hits, start=1)
        ]

        # Skip the generation call entirely when retrieval found nothing --
        # prompting a model with no context invites a hallucinated answer.
        if not hits:
            return Answer(
                question=question,
                answer=NO_CONTEXT_MESSAGE,
                sources=[],
                bytes_billed=self._bytes_billed,
            )

        prompt = build_prompt(question, hits, self.cfg.max_doc_chars)
        answer = self.generate(prompt)

        return Answer(
            question=question,
            answer=answer,
            sources=sources,
            bytes_billed=self._bytes_billed,
        )
