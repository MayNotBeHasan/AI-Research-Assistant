"""Fast tests that do not download models."""
import unittest
from pathlib import Path
from src.notes_rag import chunks_for_page, NotesIndex

ROOT = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    def encode(self, texts):
        import numpy as np
        return np.ones((len(texts), 2), dtype=np.float32)


class NotesTests(unittest.TestCase):
    def test_chunk_bounds_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(80))
        chunks = list(chunks_for_page(text, 80, 15))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(c) <= 80 for c in chunks))
        self.assertTrue(text.startswith(chunks[0]))
        self.assertTrue(text.endswith(chunks[-1]))

    def test_invalid_chunk_settings(self):
        with self.assertRaises(ValueError):
            list(chunks_for_page("sample", 20, 20))

    def test_pdf_pages_and_empty_question(self):
        index = NotesIndex(ROOT / "data/Study-Notes.pdf", FakeEmbedder())
        self.assertEqual(set(index.pages), set(range(1, 7)))
        self.assertTrue(all(1 <= c["page"] <= 6 for c in index.chunks))
        with self.assertRaises(ValueError):
            index.retrieve("  ")


if __name__ == "__main__":
    unittest.main()
