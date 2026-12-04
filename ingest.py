"""Project 1 (Day 2 RAG): Idempotent sliding-window chunking and ChromaDB ingestion pipeline."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import chromadb

DEFAULT_KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
DEFAULT_DB_DIR = Path(__file__).resolve().parent / "chroma_db"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    clean = " ".join(text.split())
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(clean), step):
        piece = clean[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(clean):
            break
    return chunks


def ingest_directory(
    kb_dir: Path = DEFAULT_KB_DIR,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = "ece_knowledge",
    chunk_size: int = 500,
    overlap: int = 50,
) -> int:
    """Ingest all .md/.txt files in kb_dir into persistent ChromaDB using idempotent upsert."""
    kb_path = Path(kb_dir)
    db_path = Path(db_dir)
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(collection_name)

    if not kb_path.is_dir():
        return collection.count()

    existing = collection.get(include=["metadatas"])
    existing_by_source: dict[str, set[str]] = {}
    for meta in existing.get("metadatas") or []:
        if isinstance(meta, dict) and "source" in meta:
            src = str(meta["source"])
            existing_by_source.setdefault(src, set()).add(str(meta.get("source_hash", "")))

    docs, ids, metas = [], [], []
    changed_sources: list[str] = []
    for path in sorted(kb_path.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        source_hash = hashlib.sha256(f"{chunk_size}:{overlap}:{text}".encode("utf-8")).hexdigest()[:16]
        if existing_by_source.get(path.name) == {source_hash}:
            continue
        changed_sources.append(path.name)
        for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            docs.append(chunk)
            ids.append(f"{path.name}::chunk_{idx}")
            metas.append({"source": path.name, "chunk_index": idx, "source_hash": source_hash})

    for source in changed_sources:
        collection.delete(where={"source": source})
    if docs:
        collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ECE knowledge base into ChromaDB.")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    args = parser.parse_args()

    total = ingest_directory(args.kb_dir, args.db_dir)
    print(f"Ingestion complete. Collection 'ece_knowledge' now holds {total} chunks.")


if __name__ == "__main__":
    main()
