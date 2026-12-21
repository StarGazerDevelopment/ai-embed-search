"""Embedding backends: hashing vectorizer (offline) and Ollama /api/embed."""
from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request

DEFAULT_OLLAMA = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
HASH_DIM = 512
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str):
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def hash_embedding(text: str, dim: int = HASH_DIM):
    """Deterministic bag-of-words hashing vector (L2-normalized)."""
    vec = [0.0] * dim
    tokens = tokenize(text)
    for i, tok in enumerate(tokens):
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little")
        idx = raw % dim
        sign = 1.0 if (raw >> 63) == 0 else -1.0
        # Bigrams help a little for phrase-ish matching.
        weight = 1.0 + (0.25 if i > 0 else 0.0)
        vec[idx] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def ollama_available(base_url: str = DEFAULT_OLLAMA, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def ollama_embed(texts, model: str = DEFAULT_EMBED_MODEL, base_url: str = DEFAULT_OLLAMA, timeout: float = 60.0):
    """Call Ollama /api/embed. Returns list of vectors; raises RuntimeError on failure."""
    if isinstance(texts, str):
        texts = [texts]
    payload = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Ollama embed HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"Ollama embed failed: {type(exc).__name__}: {exc}") from exc
    vectors = data.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise RuntimeError(f"Unexpected Ollama embed response: {str(data)[:200]}")
    return vectors
