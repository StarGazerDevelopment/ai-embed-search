# ai-embed-search

Search your local text/markdown/code files with semantic embeddings — **zero
dependencies** (Python 3.8+ stdlib only).

Two backends:

1. **Ollama** (if running at `http://127.0.0.1:11434`) — uses a real embedding
   model via `/api/embed` (default `nomic-embed-text`, or `--embed-model`).
2. **Hashing fallback** (`--backend hash`) — deterministic bag-of-words hashing
   vectorizer. Works offline with no models, but is lexical, not semantic.

## Usage

```bash
# Index a folder (chunks files into overlapping windows)
python -m ai_embed_search index --path ./docs --index .embed_index.json

# Search (default backend: auto -> ollama if available, else hash)
python -m ai_embed_search search "how does memory bandwidth affect tokens per second" --index .embed_index.json -k 5

# Force offline hashing backend
python -m ai_embed_search index --path ./docs --backend hash --index .embed_index.json
python -m ai_embed_search search "bandwidth" --backend hash --index .embed_index.json
```

## Output

Results are ranked by cosine similarity and show file path, line range, score,
and a content snippet (or `--json` for machine-readable output).

## Honest scope

- The hashing backend is **lexical** (token overlap), not semantic. It will
  miss synonyms.
- Ollama embeddings require Ollama running locally with an embedding model
  pulled (`ollama pull nomic-embed-text`). If unavailable, the tool reports
  the error or falls back only when `--backend auto` and you allow it.
- Vectors are stored in a plain JSON file; fine for thousands of chunks, not
  a vector database.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover hashing vectors, cosine similarity, chunking, index/search CLI
(with hashing backend), and graceful error handling.

## License

MIT
