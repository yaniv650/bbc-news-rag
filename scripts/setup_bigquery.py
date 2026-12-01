#!/usr/bin/env python
"""One-time setup: create the RAG dataset and build the document table.

Safe to re-run -- the dataset creation is idempotent and the table is rebuilt
with CREATE OR REPLACE. Re-run it whenever the source table gains new rows.

    python scripts/setup_bigquery.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.cloud import bigquery  # noqa: E402

from rag.config import settings  # noqa: E402


def main() -> int:
    client = bigquery.Client(project=settings.project, location=settings.location)

    dataset_id = f"{settings.project}.{settings.rag_dataset}"
    dataset = bigquery.Dataset(dataset_id)
    dataset.location = settings.location
    dataset.description = "RAG artifacts over ai_us.bbc_news"
    client.create_dataset(dataset, exists_ok=True)
    print(f"dataset ready: {dataset_id} ({settings.location})")

    print("building document table (copies existing embeddings, none recomputed)...")
    job = client.query(
        settings.load_sql("01_build_news_docs.sql"), location=settings.location
    )
    job.result()

    table_id = f"{dataset_id}.{settings.docs_table}"
    table = client.get_table(table_id)
    print(f"built {table_id}: {table.num_rows:,} rows, {table.num_bytes / 1e6:.1f} MB")

    src = client.get_table(f"{settings.project}.{settings.source_table}")
    print(f"source had {src.num_rows:,} rows; duplicates collapsed on (title, body)")
    print("\nsetup complete. try:  python ask.py \"why did oil prices rise?\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
