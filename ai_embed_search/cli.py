"""CLI for ai-embed-search (stdlib only)."""
from __future__ import annotations

import argparse
import json
import os
import sys

from ai_embed_search.embeddings import DEFAULT_EMBED_MODEL, DEFAULT_OLLAMA, ollama_available
from ai_embed_search.indexer import index_path, load_index, save_index, search_index


def build_parser():
    parser = argparse.ArgumentParser(
        prog="ai-embed-search",
        description="Local semantic-ish search over files using Ollama embeddings or a hashing fallback.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Index files")
    p_idx.add_argument("--path", required=True)
    p_idx.add_argument("--index", default=".embed_index.json")
    p_idx.add_argument("--backend", choices=["auto", "hash", "ollama"], default="auto")
    p_idx.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p_idx.add_argument("--ollama-url", default=DEFAULT_OLLAMA)
    p_idx.add_argument("--chunk-chars", type=int, default=800)
    p_idx.add_argument("--overlap", type=int, default=120)

    p_search = sub.add_parser("search", help="Search an existing index")
    p_search.add_argument("query")
    p_search.add_argument("--index", default=".embed_index.json")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--backend", choices=["auto", "hash", "ollama"], default=None)
    p_search.add_argument("--embed-model", default=None)
    p_search.add_argument("--ollama-url", default=DEFAULT_OLLAMA)
    p_search.add_argument("--json", action="store_true")

    p_info = sub.add_parser("info", help="Show index metadata")
    p_info.add_argument("--index", default=".embed_index.json")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "index":
        if not os.path.exists(args.path):
            print(f"error: path does not exist: {args.path}", file=sys.stderr)
            return 2
        try:
            index = index_path(
                args.path,
                backend=args.backend,
                embed_model=args.embed_model,
                ollama_url=args.ollama_url,
                chunk_chars=args.chunk_chars,
                overlap=args.overlap,
                progress=lambda msg: print(msg, file=sys.stderr),
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        save_index(index, args.index)
        print(
            f"indexed {len(index['chunks'])} chunks from {index['files_scanned']} files "
            f"using backend={index['backend']} model={index['embed_model']} -> {args.index}"
        )
        if args.backend == "auto":
            print(
                "backend auto note: Ollama "
                + ("was available" if ollama_available(args.ollama_url) else "was NOT available (used hashing fallback)")
            )
        return 0
    if args.command == "search":
        try:
            index = load_index(args.index)
        except OSError as exc:
            print(f"error reading index: {exc}", file=sys.stderr)
            return 2
        try:
            results = search_index(
                index,
                args.query,
                k=args.k,
                backend=args.backend,
                embed_model=args.embed_model,
                ollama_url=args.ollama_url,
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            if not results:
                print("no results")
            for r in results:
                print(f"{r['score']:.4f}  {r['path']}:{r['start_line']}-{r['end_line']}")
                print(f"        {r['snippet']}")
        return 0
    if args.command == "info":
        try:
            index = load_index(args.index)
        except OSError as exc:
            print(f"error reading index: {exc}", file=sys.stderr)
            return 2
        print(
            json.dumps(
                {
                    "backend": index.get("backend"),
                    "embed_model": index.get("embed_model"),
                    "dim": index.get("dim"),
                    "chunks": len(index.get("chunks", [])),
                    "files_scanned": index.get("files_scanned"),
                },
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
