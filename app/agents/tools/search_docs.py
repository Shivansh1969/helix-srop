"""
search_docs tool — used by KnowledgeAgent.

Queries the vector store for relevant documentation chunks.
Returns chunk IDs, scores, and content so the agent can cite sources.
"""
import asyncio
from dataclasses import dataclass

from app.rag.store import get_collection, get_embedder


@dataclass
class DocChunk:
    chunk_id: str
    score: float
    content: str
    metadata: dict  # e.g. {"product_area": "security", "source": "deploy-keys.md"}


async def search_docs(
    query: str,
    k: int = 5,
    product_area: str | None = None,
) -> list[DocChunk]:
    """
    Search the vector store for top-k relevant chunks.

    Args:
        query: natural language query from the user
        k: number of chunks to return
        product_area: optional metadata filter (e.g. "security", "ci-cd")

    Returns:
        List of DocChunk ordered by descending similarity score.
    """
    collection = get_collection()
    model = get_embedder()

    # 1. Embed the query with the SAME model used at ingest.
    #    Push the CPU work to a thread so we don't block the event loop.
    query_embedding = await asyncio.to_thread(
        lambda: model.encode([query], convert_to_numpy=True)[0].tolist()
    )

    # 2. Optional metadata filter. Chroma's `where` is None when no filter.
    where = {"product_area": product_area} if product_area else None

    # 3. Query Chroma. Also blocking, so to_thread.
    result = await asyncio.to_thread(
        lambda: collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
        )
    )

    # 4. Chroma returns nested lists (one inner list per query).
    #    We sent one query, so we always index into [0].
    ids = result["ids"][0]
    distances = result["distances"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]

    chunks: list[DocChunk] = []
    for chunk_id, dist, doc, md in zip(ids, distances, documents, metadatas):
        # Cosine distance in [0, 2]; clamp similarity into [0, 1].
        score = max(0.0, min(1.0, 1.0 - dist))
        chunks.append(
            DocChunk(
                chunk_id=chunk_id,
                score=score,
                content=doc,
                metadata=md or {},
            )
        )
    return chunks