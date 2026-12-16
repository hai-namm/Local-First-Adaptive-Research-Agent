import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.research.arxiv import (
    clean_query_string,
    compute_rank_score,
    cosine_similarity,
    extract_arxiv_id,
)
from src.research.openalex import extract_arxiv_id_from_work, reconstruct_abstract


class TestArxivUtils(unittest.TestCase):
    def test_extract_arxiv_id(self):
        self.assertEqual(extract_arxiv_id("https://arxiv.org/abs/2106.09685v2"), "2106.09685")
        self.assertEqual(extract_arxiv_id("2305.14314v1"), "2305.14314")
        self.assertEqual(extract_arxiv_id("2401.00001"), "2401.00001")

    def test_clean_query_string(self):
        raw = "flash_attention__v2: IO-complexity & speed?"
        cleaned = clean_query_string(raw)
        self.assertNotIn("_", cleaned)
        self.assertNotIn(":", cleaned)
        self.assertIn("flash attention v2 IO-complexity speed", cleaned)

    def test_cosine_similarity(self):
        v1 = [1.0, 0.0, 0.0]
        v2 = [1.0, 0.0, 0.0]
        self.assertAlmostEqual(cosine_similarity(v1, v2), 1.0)

        v3 = [0.0, 1.0, 0.0]
        self.assertAlmostEqual(cosine_similarity(v1, v3), 0.0)

        v_zero = [0.0, 0.0, 0.0]
        self.assertEqual(cosine_similarity(v1, v_zero), 0.0)

    def test_openalex_reconstruct_abstract(self):
        inv = {"Low-Rank": [0], "Adaptation": [1], "reduces": [2], "parameters.": [3]}
        self.assertEqual(reconstruct_abstract(inv), "Low-Rank Adaptation reduces parameters.")
        self.assertEqual(reconstruct_abstract(None), "")

    def test_openalex_extract_arxiv_id(self):
        work_url = {
            "locations": [{"landing_page_url": "http://arxiv.org/abs/2305.18290v3"}],
        }
        self.assertEqual(extract_arxiv_id_from_work(work_url), "2305.18290")

        work_doi = {
            "doi": "https://doi.org/10.48550/arxiv.2106.09685",
            "locations": [],
        }
        self.assertEqual(extract_arxiv_id_from_work(work_doi), "2106.09685")

    def test_compute_rank_score_citation_boost(self):
        base = compute_rank_score(0.75, 0)
        seminal = compute_rank_score(0.75, 10000)
        self.assertAlmostEqual(base, 0.75)
        self.assertGreater(seminal, base)
        self.assertLessEqual(seminal - base, 0.081)


if __name__ == "__main__":
    unittest.main()

