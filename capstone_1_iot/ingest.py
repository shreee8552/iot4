"""Capstone 1 (IoT Fleet): Save domain rules to ChromaDB safely."""

from __future__ import annotations

import hashlib
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent


def _extract_markdown_chunks(path: Path) -> tuple[str, list[tuple[str, str, str]]]:
    """Extract content hash and (doc_id, chunk_text, section) tuples from a Markdown spec file."""
    raw_text = path.read_text(encoding="utf-8")
    source_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]
    chunks: list[tuple[str, str, str]] = []
    heading = path.stem.replace("_", " ")
    for line_idx, raw_line in enumerate(raw_text.splitlines()):
        clean = raw_line.strip()
        if not clean:
            continue
        if clean.startswith("#"):
            heading_text = clean.lstrip("#").strip()
            if heading_text:
                heading = heading_text
            continue
        body = clean.lstrip("-* ").strip()
        if len(body) <= 10:
            continue
        chunk_text = f"{heading}: {body}" if heading else body
        chunks.append((f"{path.name}::{line_idx}", chunk_text, heading))
    return source_hash, chunks


def ingest_domain_kb(data_dir: Path | None = None, db_dir: Path | None = None) -> int:
    """Idempotently index Markdown hardware specs from data_dir, skipping unchanged files."""
    data_dir = data_dir or (BASE_DIR / "data")
    db_dir = db_dir or (BASE_DIR / "capstone_memory")
    db_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(db_dir))
    col = client.get_or_create_collection("iot_specs")
    if not data_dir.is_dir():
        return col.count()

    existing = col.get(include=["metadatas"])
    existing_by_source: dict[str, set[str]] = {}
    for meta in existing.get("metadatas") or []:
        if isinstance(meta, dict) and "source" in meta:
            src = str(meta["source"])
            existing_by_source.setdefault(src, set()).add(str(meta.get("source_hash", "")))

    docs, ids, metas = [], [], []
    changed_sources: list[str] = []
    for path in sorted(data_dir.glob("*.md")):
        source_hash, file_chunks = _extract_markdown_chunks(path)
        if existing_by_source.get(path.name) == {source_hash}:
            continue
        changed_sources.append(path.name)
        for doc_id, chunk_text, section in file_chunks:
            docs.append(chunk_text)
            ids.append(doc_id)
            metas.append({"source": path.name, "section": section, "source_hash": source_hash})

    for source in changed_sources:
        col.delete(where={"source": source})
    if docs:
        col.upsert(documents=docs, ids=ids, metadatas=metas)
    return col.count()


if __name__ == "__main__":
    print(f"Indexed {ingest_domain_kb()} IoT spec rules.")
