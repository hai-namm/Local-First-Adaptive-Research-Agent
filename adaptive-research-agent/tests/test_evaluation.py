import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import (
    calculate_benchmark_summary,
    calculate_checklist_coverage,
    calculate_retrieval_recall,
    detect_abstention,
)


class TestEvaluationMetrics(unittest.TestCase):
    def test_retrieval_recall_ignores_version_suffix(self):
        result = calculate_retrieval_recall(
            ["2106.09685", "2305.14314"],
            ["2106.09685v2", "9999.00001"],
        )
        self.assertEqual(result["recall"], 0.5)
        self.assertIn("2106.09685", result["matched"])
        self.assertEqual(result["missing"], ["2305.14314"])

    def test_retrieval_recall_empty_expected_is_none(self):
        result = calculate_retrieval_recall([], ["2106.09685"])
        self.assertIsNone(result["recall"])
        self.assertEqual(result["expected_count"], 0)

    def test_checklist_coverage_matches_paraphrase(self):
        text = (
            "LoRA freezes the pretrained weights and decomposes the weight update "
            "into two low-rank matrices. The rank r is much smaller than the hidden "
            "dimension. The adapters can be merged, adding no extra inference latency."
        )
        result = calculate_checklist_coverage(
            [
                "pretrained weights are frozen",
                "weight update is a product of two low-rank matrices",
                "rank is much smaller than the hidden dimension",
                "can be merged so no extra inference latency",
            ],
            text,
        )
        self.assertEqual(result["total_count"], 4)
        self.assertEqual(result["covered_count"], 4)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["missing_items"], [])

    def test_checklist_coverage_reports_missing_items(self):
        result = calculate_checklist_coverage(
            ["paged optimizers", "double quantization"],
            "QLoRA uses 4-bit NormalFloat quantization and LoRA adapters.",
        )
        self.assertEqual(result["covered_count"], 0)
        self.assertEqual(result["coverage"], 0.0)
        self.assertEqual(len(result["missing_items"]), 2)

    def test_abstention_detection(self):
        self.assertTrue(detect_abstention("INSUFFICIENT_EVIDENCE: no papers found."))
        self.assertTrue(
            detect_abstention("The paper 'HyperLoRA-X' was not found on arXiv.")
        )
        self.assertTrue(
            detect_abstention("Hệ thống không tìm thấy tài liệu phù hợp.")
        )
        self.assertFalse(
            detect_abstention("LoRA freezes the pretrained weights and trains low-rank adapters.")
        )

    def test_benchmark_summary_aggregates_new_metrics(self):
        results = [
            {
                "tier": "LOCAL", "cache_hit": False, "critic_status": "PASS",
                "escalated": False, "latency": 2.0, "cost_adaptive": 0.0,
                "cost_pure_cloud": 0.02, "evidence_recall": 1.0,
                "paper_recall": 1.0, "checklist_coverage": 0.75,
                "checklist_total": 4, "checklist_covered": 3,
                "should_abstain": False, "abstained": False,
            },
            {
                "tier": "CLOUD", "cache_hit": False, "critic_status": "PARTIAL_PASS",
                "escalated": True, "latency": 4.0, "cost_adaptive": 0.01,
                "cost_pure_cloud": 0.02, "evidence_recall": 0.0,
                "paper_recall": 0.5, "checklist_coverage": 0.5,
                "checklist_total": 4, "checklist_covered": 2,
                "should_abstain": False, "abstained": False,
            },
            {
                "tier": "LOCAL", "cache_hit": False, "critic_status": "FAIL",
                "escalated": False, "latency": 1.0, "cost_adaptive": 0.0,
                "cost_pure_cloud": 0.0, "evidence_recall": None,
                "paper_recall": None, "checklist_coverage": None,
                "checklist_total": 0, "checklist_covered": 0,
                "should_abstain": True, "abstained": True,
                "abstention_correct": True,
            },
        ]
        summary = calculate_benchmark_summary(results)

        self.assertEqual(summary["total_queries"], 3)
        self.assertEqual(summary["avg_evidence_recall_pct"], 50.0)
        self.assertEqual(summary["avg_paper_recall_pct"], 75.0)
        self.assertEqual(summary["avg_checklist_coverage_pct"], 62.5)
        self.assertEqual(summary["checklist_items_total"], 8)
        self.assertEqual(summary["checklist_items_covered"], 5)
        self.assertEqual(summary["abstention_accuracy_pct"], 100.0)
        self.assertEqual(summary["false_abstention_count"], 0)


if __name__ == "__main__":
    unittest.main()
