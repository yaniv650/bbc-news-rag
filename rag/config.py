"""Configuration, resolved from environment variables with working defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


@dataclass(frozen=True)
class Settings:
    project: str = os.getenv("BQ_PROJECT", "yaniv-650-dev")
    source_table: str = os.getenv("BQ_SOURCE_TABLE", "ai_us.bbc_news")
    rag_dataset: str = os.getenv("BQ_RAG_DATASET", "bbc_rag")
    docs_table: str = os.getenv("BQ_DOCS_TABLE", "news_docs")
    location: str = os.getenv("BQ_LOCATION", "US")
    connection: str = os.getenv(
        "BQ_CONNECTION",
        "projects/yaniv-650-dev/locations/us/connections/conn_3",
    )
    # Must match how the source column was generated. See sql/02_retrieve.sql.
    embed_model: str = os.getenv("EMBED_MODEL", "text-embedding-005")
    embed_task_type: str = os.getenv("EMBED_TASK_TYPE", "CLASSIFICATION")
    gen_model: str = os.getenv("GEN_MODEL", "gemini-2.5-flash")

    top_k: int = int(os.getenv("TOP_K", "8"))
    max_distance: float = float(os.getenv("MAX_DISTANCE", "0.40"))
    max_doc_chars: int = int(os.getenv("MAX_DOC_CHARS", "4000"))

    def load_sql(self, name: str) -> str:
        """Read a SQL stage file and substitute the structural placeholders.

        Only identifiers (project, dataset, model names) are substituted here.
        Anything derived from user input travels as a BigQuery query parameter,
        never through string formatting.
        """
        template = (SQL_DIR / name).read_text(encoding="utf-8")
        return template.format(
            project=self.project,
            source_table=self.source_table,
            rag_dataset=self.rag_dataset,
            docs_table=self.docs_table,
            connection=self.connection,
            embed_model=self.embed_model,
            embed_task_type=self.embed_task_type,
            gen_model=self.gen_model,
        )


settings = Settings()
