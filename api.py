"""HTTP interface for the BBC news RAG system.

    uvicorn api:app --reload

Then open http://localhost:8000 for the web page, or call the API directly:

    curl -s localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question": "why did oil prices rise?"}'
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import RagPipeline, settings

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="BBC News RAG",
    description="Retrieval-augmented QA over yaniv-650-dev.ai_us.bbc_news",
    version="1.0.0",
)

# Built once at import: the BigQuery client is thread-safe and reusable, and
# constructing one per request would re-resolve credentials every time.
pipeline = RagPipeline()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["why did oil prices rise?"])
    top_k: int | None = Field(None, ge=1, le=50)
    max_distance: float | None = Field(None, gt=0, le=2.0)


class SourceOut(BaseModel):
    rank: int
    doc_id: str
    title: str
    distance: float
    snippet: str


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]
    bytes_billed: int


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the single-page UI.

    The page is one self-contained file with no external assets, so it is
    returned directly rather than through a StaticFiles mount.
    """
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "docs_table": f"{settings.project}.{settings.rag_dataset}.{settings.docs_table}",
        "embed_model": settings.embed_model,
        "gen_model": settings.gen_model,
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        result = pipeline.ask(
            req.question, top_k=req.top_k, max_distance=req.max_distance
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"backend failure: {exc}") from exc
    return AskResponse(**asdict(result))
