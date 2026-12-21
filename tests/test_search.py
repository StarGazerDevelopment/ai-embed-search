import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from ai_embed_search.cli import main
from ai_embed_search.embeddings import cosine_similarity, hash_embedding
from ai_embed_search.indexer import chunk_text, index_path, search_index


class TestEmbeddings(unittest.TestCase):
    def test_hash_embedding_deterministic_and_normalized(self):
        a = hash_embedding("hello world")
        b = hash_embedding("hello world")
        self.assertEqual(a, b)
        norm = sum(v * v for v in a) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=6)
        self.assertEqual(sum(v * v for v in hash_embedding("")) ** 0.5, 0.0)

    def test_cosine_similarity(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine_similarity([], []), 0.0)

    def test_chunk_text_overlap(self):
        text = "\n".join(f"line {i} some words here" for i in range(100))
        chunks = chunk_text(text, chunk_chars=200, overlap=40)
        self.assertGreater(len(chunks), 3)
        self.assertEqual(chunks[0]["start_line"], 1)
        self.assertLessEqual(chunks[-1]["end_line"], 100)
        with self.assertRaises(ValueError):
            chunk_text(text, chunk_chars=0)


class TestIndexSearch(unittest.TestCase):
    def _make_files(self, tmp):
        with open(os.path.join(tmp, "memory.md"), "w", encoding="utf-8") as fh:
            fh.write("LLM decode speed is limited by memory bandwidth on CPUs.\n" * 5)
        with open(os.path.join(tmp, "cooking.txt"), "w", encoding="utf-8") as fh:
            fh.write("How to bake sourdough bread with flour and water.\n" * 5)
        with open(os.path.join(tmp, "skip.bin"), "wb") as fh:
            fh.write(b"\x00\x01\x02")

    def test_index_and_search_hash_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_files(tmp)
            index = index_path(tmp, backend="hash")
            self.assertEqual(index["backend"], "hash")
            self.assertEqual(index["files_scanned"], 2)
            results = search_index(index, "memory bandwidth tokens", k=3, backend="hash")
            self.assertTrue(results)
            self.assertEqual(results[0]["path"], "memory.md")
            self.assertGreater(results[0]["score"], 0.0)

    def test_ollama_search_against_hash_index_errors_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_files(tmp)
            index = index_path(tmp, backend="hash")
            with self.assertRaises(RuntimeError) as ctx:
                search_index(index, "bread", backend="ollama")
            self.assertIn("hash backend", str(ctx.exception))

    def test_cli_index_search_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._make_files(tmp)
            idx_path = os.path.join(tmp, "idx.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["index", "--path", tmp, "--backend", "hash", "--index", idx_path])
            self.assertEqual(rc, 0)
            self.assertIn("backend=hash", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["search", "sourdough bread", "--backend", "hash", "--index", idx_path, "--json"])
            self.assertEqual(rc, 0)
            results = json.loads(buf.getvalue())
            self.assertEqual(results[0]["path"], "cooking.txt")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["info", "--index", idx_path])
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertEqual(info["backend"], "hash")
            self.assertGreater(info["chunks"], 0)

            rc = main(["search", "x", "--index", os.path.join(tmp, "missing.json")])
            self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
