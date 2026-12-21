"""Local semantic file search with Ollama embeddings or a hashing fallback."""
from .embeddings import (  # noqa: F401
    cosine_similarity,
    hash_embedding,
    ollama_embed,
    ollama_available,
)
from .indexer import chunk_text, index_path, search_index  # noqa: F401

__version__ = "1.0.0"
