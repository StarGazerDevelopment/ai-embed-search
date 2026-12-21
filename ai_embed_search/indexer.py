"""Chunking, indexing, and searching."""
from __future__ import annotations

import json
import os

from .embeddings import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA,
    cosine_similarity,
    hash_embedding,
    ollama_embed,
)

DEFAULT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".py", ".js", ".ts", ".json", ".csv",
    ".yml", ".yaml", ".toml", ".rst", ".html", ".css", ".c", ".h", ".cpp",
    ".rs", ".go", ".java", ".sh", ".ps1",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "dist", "build", ".embed_cache"}


def chunk_text(text: str, chunk_chars: int = 800, overlap: int = 120):
    """Split text into overlapping character windows with line numbers."""
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be > 0")
    overlap = max(0, min(overlap, chunk_chars // 2))
    lines = text.splitlines()
    # Build with line tracking.
    chunks = []
    start_line = 1
    buf = []
    size = 0
    for idx, line in enumerate(lines, start=1):
        addition = len(line) + 1
        if size + addition > chunk_chars and buf:
            chunk = "\n".join(buf)
            chunks.append({"text": chunk, "start_line": start_line, "end_line": idx - 1})
            # keep an overlap tail
            tail = chunk[-overlap:] if overlap > 0 else ""
            buf = [tail] if tail else []
            start_line = idx
            size = len(tail)
        buf.append(line)
        size += addition
    if buf:
        chunks.append({"text": "\n".join(buf), "start_line": start_line, "end_line": len(lines)})
    return chunks


def _walk(path: str, extensions):
    if os.path.isfile(path):
        yield path
        return
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if extensions and os.path.splitext(name)[1].lower() not in extensions:
                continue
            yield os.path.join(root, name)


def _embed_dispatch(backend, texts, embed_model, ollama_url):
    if backend == "hash":
        return [hash_embedding(t) for t in texts]
    return ollama_embed(texts, model=embed_model, base_url=ollama_url)


def index_path(
    path: str,
    *,
    backend: str = "auto",
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA,
    chunk_chars: int = 800,
    overlap: int = 120,
    extensions=None,
    max_file_bytes: int = 512 * 1024,
    progress=None,
):
    """Build an index dict from a file or directory."""
    if backend not in ("auto", "hash", "ollama"):
        raise ValueError("backend must be auto, hash, or ollama")
    if backend == "auto":
        from .embeddings import ollama_available

        backend = "ollama" if ollama_available(ollama_url) else "hash"
    exts = DEFAULT_EXTENSIONS if extensions is None else set(extensions)
    records = []
    files_scanned = 0
    for file_path in _walk(path, exts):
        try:
            if os.path.getsize(file_path) > max_file_bytes:
                continue
            with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        files_scanned += 1
        for chunk in chunk_text(text, chunk_chars, overlap):
            records.append(
                {
                    "path": os.path.relpath(file_path, path if os.path.isdir(path) else os.path.dirname(path) or "."),
                    "start_line": chunk["start_line"],
                    "end_line": chunk["end_line"],
                    "text": chunk["text"],
                }
            )
        if progress and files_scanned % 25 == 0:
            progress(f"scanned {files_scanned} files, {len(records)} chunks")
    if not records:
        return {
            "backend": backend,
            "embed_model": embed_model if backend == "ollama" else "hash-512",
            "dim": 512 if backend == "hash" else None,
            "chunks": [],
            "files_scanned": files_scanned,
        }
    vectors = _embed_dispatch(backend, [r["text"] for r in records], embed_model, ollama_url)
    for rec, vec in zip(records, vectors):
        rec["vector"] = vec
    return {
        "backend": backend,
        "embed_model": embed_model if backend == "ollama" else "hash-512",
        "dim": len(vectors[0]) if vectors else None,
        "chunks": records,
        "files_scanned": files_scanned,
    }


def save_index(index: dict, filepath: str):
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(index, fh)
    return filepath


def load_index(filepath: str):
    with open(filepath, "r", encoding="utf-8") as fh:
        return json.load(fh)


def search_index(
    index: dict,
    query: str,
    *,
    k: int = 5,
    backend: str | None = None,
    embed_model: str | None = None,
    ollama_url: str = DEFAULT_OLLAMA,
):
    """Rank indexed chunks by cosine similarity to the query."""
    chunks = index.get("chunks") or []
    if not chunks:
        return []
    eff_backend = backend or index.get("backend") or "hash"
    if eff_backend == "auto":
        from .embeddings import ollama_available

        eff_backend = "ollama" if ollama_available(ollama_url) else "hash"
    model = embed_model or index.get("embed_model") or DEFAULT_EMBED_MODEL
    if eff_backend == "value":
        eff_backend = index.get("backend", "hash")
    if eff_backend == "ollama" and index.get("backend") != "ollama":
        raise RuntimeError(
            "index was built with the hash backend; rebuild the index with --backend ollama "
            "or search with --backend hash"
        )
    qvec = _embed_dispatch(eff_backend, [query], model, ollama_url)[0]
    scored = []
    for chunk in chunks:
        vec = chunk.get("vector")
        if not vec:
            continue
        scored.append(
            {
                "path": chunk.get("path"),
                "start_line": chunk.get("start_line"),
                "end_line": chunk.get("end_line"),
                "score": round(cosine_similarity(qvec, vec), 5),
                "snippet": (chunk.get("text") or "")[:240].replace("\n", " "),
            }
        )
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[: max(1, int(k))]
