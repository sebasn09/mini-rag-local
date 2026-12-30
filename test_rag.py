import unittest

import numpy as np

from rag import build_messages, chunk_text, cosine_top_k


class RagTests(unittest.TestCase):
    def test_chunk_overlap_and_coverage(self):
        text = " ".join(f"palabra{i}" for i in range(300))
        chunks = chunk_text(text, chunk_size=180, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(c) <= 180 for c in chunks))

    def test_invalid_chunk_parameters(self):
        with self.assertRaises(ValueError):
            chunk_text("hola", chunk_size=100, overlap=100)

    def test_cosine_retrieval_order(self):
        matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
        hits = cosine_top_k(np.array([1.0, 0.0]), matrix, k=2)
        self.assertEqual(hits[0][0], 0)
        self.assertEqual(hits[1][0], 2)
        self.assertAlmostEqual(hits[0][1], 1.0)

    def test_prompt_requires_context_and_citations(self):
        hits = [({"source": "notas.md", "chunk": 1, "text": "RAG recupera fragmentos."}, 0.95)]
        messages = build_messages("¿Qué hace RAG?", hits)
        self.assertIn("notas.md", messages[1]["content"])
        self.assertIn("[Fuente 1]", messages[1]["content"])
        self.assertIn("EXCLUSIVAMENTE", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
