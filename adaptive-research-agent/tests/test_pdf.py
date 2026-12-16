import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.research.pdf import _normalize_page_text, chunk_text


class TestPdfChunking(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(chunk_text("   \n\n  "), [])

    def test_paragraphs_are_packed_together(self):
        text = (
            "Switch Transformer uses top-1 expert routing. It reduces compute per token.\n\n"
            "Mixtral uses top-2 expert routing. It activates two experts per token."
        )
        chunks = chunk_text(text, chunk_size=1000, chunk_overlap=100)

        self.assertEqual(len(chunks), 1)
        self.assertIn("Switch Transformer", chunks[0])
        self.assertIn("Mixtral", chunks[0])
        # Ranh giới paragraph phải được giữ lại trong chunk.
        self.assertIn("\n\n", chunks[0])

    def test_pdf_line_wraps_are_joined_but_blank_lines_are_kept(self):
        raw = "This is a wrapped\nline inside one paragraph.\n\nA second paragraph."
        normalized = _normalize_page_text(raw)

        self.assertIn("wrapped line inside", normalized)
        self.assertIn("\n\n", normalized)

    def test_hyphenated_line_break_is_repaired(self):
        normalized = _normalize_page_text("informa-\ntion about routing")
        self.assertIn("information about routing", normalized)

    def test_oversized_paragraph_splits_near_sentences_and_respects_size(self):
        paragraph = " ".join(
            ["This sentence describes expert routing and capacity factor."] * 12
        )
        chunks = chunk_text(paragraph, chunk_size=220, chunk_overlap=40)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 220 for c in chunks))
        # Không được cắt giữa một từ.
        for chunk in chunks:
            self.assertFalse(chunk.endswith(" capacit"))
            self.assertFalse(chunk.startswith("y factor"))

    def test_hard_split_without_punctuation_still_makes_progress(self):
        chunks = chunk_text("x" * 500, chunk_size=100, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 100 for c in chunks))
        self.assertEqual("".join(chunks).count("x"), 500)

    def test_overlap_is_preserved_between_chunks(self):
        text = (
            "Alpha beta gamma delta epsilon zeta eta theta iota kappa.\n\n"
            "Lambda mu nu xi omicron pi rho sigma tau upsilon phi."
        )
        chunks = chunk_text(text, chunk_size=70, chunk_overlap=20)

        self.assertGreater(len(chunks), 1)
        # Chunk sau phải chứa một phần đuôi của chunk trước (overlap).
        tail_words = chunks[0].split()[-2:]
        self.assertTrue(any(word in chunks[1] for word in tail_words))


if __name__ == "__main__":
    unittest.main()
