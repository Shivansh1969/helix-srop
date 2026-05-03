"""
RAG ingest CLI.

Usage:
    python -m app.rag.ingest --path docs/
    python -m app.rag.ingest --path docs/ --chunk-size 512 --chunk-overlap 64

Reads markdown files, chunks them, embeds, and writes to the vector store.
"""
import argparse
import asyncio
import hashlib
import re
from pathlib import Path

import chromadb
import yaml
from sentence_transformers import SentenceTransformer

from app.settings import settings

from app.rag.store import COLLECTION_NAME, EMBEDDER_MODEL

EMBED_BATCH_SIZE = 32

# Matches lines starting with ## or ### (H2 / H3). Captures the heading text.
HEADING_RE = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)


def _strip_frontmatter(text: str) -> str:
    """Remove YAML frontmatter (the ---...--- block at the top) if present."""
    if not text.startswith("---"):
        return text
    parts = text.split("---", 2)
    if len(parts) < 3:
        # Malformed (no closing ---). Treat as no frontmatter.
        return text
    return parts[2].lstrip()


def _split_by_size(text: str, max_chars: int, overlap: int) -> list[str]:
    """Sub-split text into ≤max_chars pieces at sentence boundaries, with overlap."""
    if len(text) <= max_chars:
        return [text] if text.strip() else []

    # Heuristic sentence split (. ! ? followed by whitespace).
    # Imperfect ('Mr. Smith' would split) but fine for product docs.
    sentences = re.split(r"(?<=[.!?])\s+", text)

    out: list[str] = []
    current: list[str] = []
    current_len = 0
    for s in sentences:
        if current_len + len(s) > max_chars and current:
            joined = " ".join(current)
            out.append(joined)
            # Carry the tail of the previous chunk forward as overlap.
            tail = joined[-overlap:] if overlap > 0 else ""
            current = [tail, s] if tail else [s]
            current_len = len(tail) + len(s) + 1
        else:
            current.append(s)
            current_len += len(s) + 1
    if current:
        out.append(" ".join(current))
    return [c.strip() for c in out if c.strip()]


def chunk_markdown(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Heading-aware chunking with sentence-level sub-split for long sections.

    Splits at ## and ### boundaries; each section becomes a chunk. Sections
    longer than chunk_size are sub-split by sentence with `overlap` chars
    of carryover between sub-chunks.

    Frontmatter (---...---) at the top of the file is skipped automatically.
    """
    body = _strip_frontmatter(text)
    matches = list(HEADING_RE.finditer(body))

    # No headings — treat the whole body as one section.
    if not matches:
        return _split_by_size(body.strip(), chunk_size, overlap)

    chunks: list[str] = []

    # Capture any preamble before the first heading (e.g. doc-level intro).
    if matches[0].start() > 0:
        preamble = body[: matches[0].start()].strip()
        if preamble:
            chunks.extend(_split_by_size(preamble, chunk_size, overlap))

    # Walk between headings: section i runs from heading[i] to heading[i+1].
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        section = body[start:end].strip()
        if section:
            chunks.extend(_split_by_size(section, chunk_size, overlap))

    return [c for c in chunks if c.strip()]


def extract_metadata(file_path: Path, text: str) -> dict:
    """
    Parse YAML frontmatter at the top of a markdown file.

    Returns a flat dict suitable for Chroma metadata. Always includes
    `source` (filename). Lists (e.g. `tags`) are stringified because
    Chroma metadata values must be primitives.
    """
    base: dict = {"source": file_path.name}

    if not text.startswith("---"):
        return base

    parts = text.split("---", 2)
    if len(parts) < 3:
        return base

    _, frontmatter_str, _ = parts
    try:
        parsed = yaml.safe_load(frontmatter_str) or {}
    except yaml.YAMLError:
        parsed = {}

    # Coerce non-primitives so Chroma accepts them.
    for k, v in parsed.items():
        if isinstance(v, (str, int, float, bool)):
            base[k] = v
        else:
            base[k] = str(v)
    return base


def _chunk_id(file_path: Path, index: int) -> str:
    """Stable ID: same (filename, index) always yields the same ID.
    Re-running ingest overwrites cleanly via Chroma upsert.
    """
    raw = f"{file_path.name}:{index}"
    return f"chunk_{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def _embed_batched(texts: list[str], model: SentenceTransformer) -> list[list[float]]:
    """Sync embedding helper. Called via asyncio.to_thread from ingest_directory."""
    vectors = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return vectors.tolist()


async def ingest_directory(docs_path: Path, chunk_size: int, chunk_overlap: int) -> None:
    """
    Walk docs_path, chunk and embed every .md file, upsert into Chroma.
    """
    md_files = sorted(docs_path.rglob("*.md"))
    print(f"Found {len(md_files)} markdown files in {docs_path}")

    print(f"Loading embedder ({EMBEDDER_MODEL})...")
    model = SentenceTransformer(EMBEDDER_MODEL)

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    all_ids: list[str] = []
    all_documents: list[str] = []
    all_metadatas: list[dict] = []

    for file_path in md_files:
        text = file_path.read_text(encoding="utf-8")
        metadata = extract_metadata(file_path, text)
        chunks = chunk_markdown(text, chunk_size, chunk_overlap)
        print(f"  {file_path.name}: {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            all_ids.append(_chunk_id(file_path, i))
            all_documents.append(chunk)
            all_metadatas.append(dict(metadata))  # copy per chunk

    if not all_ids:
        print("No chunks to embed. Exiting.")
        return

    print(f"Embedding {len(all_ids)} chunks...")
    # CPU-bound work — push to a thread so we don't block the event loop.
    embeddings = await asyncio.to_thread(_embed_batched, all_documents, model)

    print(f"Upserting into Chroma collection '{COLLECTION_NAME}'...")
    collection.upsert(
        ids=all_ids,
        documents=all_documents,
        embeddings=embeddings,
        metadatas=all_metadatas,
    )

    print(f"Ingest complete. {len(md_files)} files, {len(all_ids)} chunks.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest docs into the vector store")
    parser.add_argument("--path", type=Path, required=True, help="Directory containing .md files")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()

    asyncio.run(ingest_directory(args.path, args.chunk_size, args.chunk_overlap))


if __name__ == "__main__":
    main()