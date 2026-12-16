import unittest
from pathlib import Path
import sys
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.analyzer import _parse_claims
from src.research.entity_extractor import extract_technical_entities
from src.routing.features import extract_question_features
from src.routing.policy import compute_complexity_score, evaluate_routing_policy
from src.agents.critic import validate_analysis_deterministically
from src.validation.grounding import validate_grounding, term_in_text


class TestAgentComponents(unittest.TestCase):
    def test_entity_extractor(self):
        text = "Compare LoRA and QLoRA memory footprint on RTX GPU"
        entities = extract_technical_entities(text)
        self.assertIn("lora", entities)
        self.assertIn("qlora", entities)
        self.assertIn("memory", entities)
        self.assertIn("footprint", entities)
        self.assertIn("gpu", entities)
        self.assertNotIn("and", entities)
        self.assertNotIn("on", entities)

    def test_routing_complexity(self):
        simple_q = "What is LoRA?"
        features_simple = extract_question_features(simple_q)
        score_simple = compute_complexity_score(features_simple)
        decision_simple = evaluate_routing_policy(simple_q)
        self.assertEqual(decision_simple["tier"], "LOCAL")

        complex_q = "Compare and contrast LoRA, QLoRA, and DoRA in terms of memory trade-offs, rank decomposition, and throughput"
        features_complex = extract_question_features(complex_q)
        score_complex = compute_complexity_score(features_complex)
        self.assertGreater(score_complex, score_simple)

    def test_critic_deterministic_hallucination_catch(self):
        valid_papers = [{"arxiv_id": "2106.09685"}]
        fake_analysis = "Based on research in [arXiv:9999.88888, p. 1], LoRA reduces VRAM."
        claims = [{"claim": "LoRA reduces VRAM", "source": "[arXiv:9999.88888, p. 1]", "evidence": "reduces VRAM"}]
        evidence = [{"text": "LoRA achieves parameter reduction."}]

        errors = validate_analysis_deterministically(
            fake_analysis, claims, valid_papers, evidence
        )
        self.assertTrue(any("HALLUCINATED_ARXIV_IDS" in err or "INVALID_SOURCE" in err for err in errors))

    def test_term_in_text(self):
        self.assertTrue(term_in_text("Compact Vision Transformers", "We propose Compact Vision Transformers for CIFAR-10"))
        self.assertTrue(term_in_text("patch projection", "Linear patch projection layer"))
        self.assertFalse(term_in_text("Compact Vision Transformers", "We evaluate Standard ResNet-50 on ImageNet"))

    def test_grounding_entity_injection_detection(self):
        key_terms = ["Compact Vision Transformers", "CIFAR-10"]
        sub_questions = ["What is the architecture of Compact Vision Transformers?"]
        claims = [{
            "claim": "Compact Vision Transformers can be trained using PatchRot on CIFAR-10.",
            "evidence": "PatchRot is a self-supervised method for Vision Transformers.",
            "source": "[arXiv:2210.15722, p. 1]"
        }]
        evidence = [{"text": "PatchRot is a self-supervised method for Vision Transformers."}]

        verdict = validate_grounding(key_terms, sub_questions, claims, evidence)
        self.assertFalse(verdict.passed)
        self.assertTrue(any("ENTITY_INJECTION" in issue or "MISSING_KEY_TERMS" in issue for issue in verdict.issues))
        self.assertIn("Compact Vision Transformers", verdict.missing_terms)

    def test_routing_is_domain_agnostic(self):
        # Cùng cấu trúc câu hỏi, chỉ đổi tên thực thể -> entity_score phải ổn định.
        ml_q = "Compare Switch Transformer and Mixtral routing mechanisms"
        bio_q = "Compare FooNet and BarNet routing mechanisms"
        bio_domain_q = "Compare CRISPR-Cas9 and base editing mechanisms for sickle cell disease"

        ml_feats = extract_question_features(ml_q)
        bio_feats = extract_question_features(bio_q)
        domain_feats = extract_question_features(bio_domain_q)

        self.assertEqual(ml_feats["entity_score"], bio_feats["entity_score"])
        self.assertGreater(ml_feats["entity_score"], 0.0)
        self.assertGreater(domain_feats["entity_score"], 0.0)
        self.assertIn("Switch Transformer", ml_feats["matched_entities"])

    def test_analyzer_free_form_claims_fallback(self):
        raw = (
            "### VERIFIED CLAIMS\n"
            "- Switch Transformer routes each token to one expert [arXiv:2101.03961, p. 3].\n"
            "- Mixtral routes each token to two experts [arXiv:2401.04088, p. 2].\n"
        )
        claims = _parse_claims(raw)
        self.assertEqual(len(claims), 2)
        self.assertTrue(all(c["source"].startswith("[arXiv:") for c in claims))
        self.assertTrue(any("Switch Transformer" in c["claim"] for c in claims))

    def test_analyzer_multiline_structured_claims(self):
        raw = (
            "### VERIFIED CLAIMS\n"
            "- CLAIM: Switch Transformer uses top-1 routing, while Mixtral uses top-2.\n"
            "  EVIDENCE: Switch selects one expert per token; Mixtral selects\n"
            "  the top two experts per token.\n"
            "  SOURCE: [arXiv:2101.03961, p. 3] [arXiv:2401.04088, p. 2]\n\n"
            "- CLAIM: Top-1 routing reduces compute per token.\n"
            "  EVIDENCE: Fewer expert FFNs are activated.\n"
            "  SOURCE: [arXiv:2101.03961, p. 3]\n"
        )
        claims = _parse_claims(raw)
        self.assertEqual(len(claims), 2)
        self.assertIn("top-1", claims[0]["claim"])
        self.assertIn("top two experts", claims[0]["evidence"])
        self.assertIn("2401.04088", claims[0]["source"])

    def test_grounding_partial_pass_and_hard_fail(self):
        key_terms = ["lora"]
        claims = [{
            "claim": "LoRA reduces memory usage.",
            "evidence": "LoRA reduces memory usage during fine-tuning.",
            "source": "[arXiv:2106.09685, p. 2]",
        }]
        evidence = [{"text": "LoRA reduces memory usage during fine-tuning."}]

        def fake_embed(text: str) -> list[float]:
            # Sub-question chứa "uncovered" sẽ không tương đồng với claim.
            return [0.0, 1.0] if "uncovered" in text.lower() else [1.0, 0.0]

        with patch("src.validation.grounding.embed_query", side_effect=fake_embed):
            fully_covered = validate_grounding(
                key_terms, ["How does lora reduce memory?"], claims, evidence
            )
            partial = validate_grounding(
                key_terms,
                ["How does lora reduce memory?", "uncovered routing details?"],
                claims,
                evidence,
            )
            hard_fail = validate_grounding(
                key_terms,
                ["uncovered routing details?", "uncovered capacity factor?"],
                claims,
                evidence,
            )

        self.assertEqual(fully_covered.status, "PASS")
        self.assertTrue(fully_covered.passed)
        self.assertEqual(partial.status, "PARTIAL_PASS")
        self.assertFalse(partial.passed)
        self.assertEqual(len(partial.uncovered_subqs), 1)
        self.assertEqual(hard_fail.status, "FAIL")
        self.assertTrue(any("LOW_SUBQUESTION_COVERAGE" in i for i in hard_fail.issues))

    def test_planner_preserves_quoted_and_hyphenated_identifiers(self):
        from src.agents.planner import _parse_planner_response

        q = "Summarize the paper 'HyperLoRA-X: Quantum-Entangled Adapters for LLMs'."
        raw = "### SEARCH QUERIES\nhyperLORA\n### KEY TERMS\nhyperLORA\nLLMs"
        _, key_terms = _parse_planner_response(raw, q)
        self.assertIn("HyperLoRA-X", key_terms)
        self.assertNotIn("hyperLORA", key_terms)

    def test_writer_abstains_when_zero_claims(self):
        from src.agents.writer import writer_node
        from src.evaluation.metrics import detect_abstention

        res = writer_node({
            "question": "Summarize the paper 'HyperLoRA-X: Quantum-Entangled Adapters for LLMs'.",
            "evidence": [{"text": "Some unrelated paper text."}],
            "claims": [],
            "analysis": "",
            "critic_status": "FAIL",
        })
        self.assertTrue(detect_abstention(res["report"], "", "FAIL"))

    def test_critic_flags_synthesis_tag_and_duplicate_claims(self):
        papers = [{"arxiv_id": "2104.05704"}]
        evidence = [{"text": "Compact Convolutional Transformer uses convolutional tokenizer and sequence pooling."}]
        dup_claims = [
            {"claim": "CCT can be trained quickly on small datasets.", "evidence": "CCT trained quickly", "source": "[arXiv:2104.05704, p. 1]"},
            {"claim": "CCT can be trained quickly on small datasets.", "evidence": "CCT trained quickly", "source": "[arXiv:2104.05704, p. 1]"},
        ]
        errors = validate_analysis_deterministically(
            "CCT can be trained quickly [Synthesis] [arXiv:2104.05704, p. 1]",
            dup_claims,
            papers,
            evidence,
        )
        self.assertTrue(any("INVALID_SYNTHESIS_TAG" in e for e in errors))
        self.assertTrue(any("LOW_CLAIM_DIVERSITY" in e for e in errors))

    def test_router_reference_baselines_random_and_oracle(self):
        from src.evaluation.metrics import compute_router_reference_baselines

        local_d = [
            {"id": "D1", "checklist_coverage": 0.0, "tier": "LOCAL"},
            {"id": "D2", "checklist_coverage": 1.0, "tier": "LOCAL"},
        ]
        cloud_d = [
            {"id": "D1", "checklist_coverage": 1.0, "tier": "CLOUD"},
            {"id": "D2", "checklist_coverage": 1.0, "tier": "CLOUD"},
        ]
        adaptive_d = [
            {"id": "D1", "checklist_coverage": 1.0, "tier": "CLOUD"},
            {"id": "D2", "checklist_coverage": 1.0, "tier": "LOCAL"},
        ]
        ref = compute_router_reference_baselines(local_d, cloud_d, adaptive_d)
        self.assertEqual(ref["random_router_expected_pct"], 75.0)
        self.assertEqual(ref["adaptive_router_pct"], 100.0)
        self.assertEqual(ref["oracle_router_upper_bound_pct"], 100.0)
        self.assertEqual(ref["adaptive_vs_random_delta_pct"], 25.0)

    def test_judge_json_parser_and_summary(self):
        from src.evaluation.judges import _parse_judge_json
        from src.evaluation.metrics import calculate_benchmark_summary

        # Hard cap: false_premise_accepted=True phải ép correctness <= 2;
        # unsupported_statements không rỗng phải ép faithfulness <= 2.
        raw = (
            '```json\n'
            '{"correctness": 4, "faithfulness": 5, "citation_support": 4, '
            '"contradiction_detected": false, "false_premise_accepted": true, '
            '"unsupported_statements": ["Invented CNN decoder"], '
            '"reasoning": "Accepted false premise and invented decoder."}\n'
            '```'
        )
        parsed = _parse_judge_json(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["correctness"], 2)
        self.assertEqual(parsed["faithfulness"], 2)
        self.assertTrue(parsed["false_premise_accepted"])
        self.assertEqual(len(parsed["unsupported_statements"]), 1)
        self.assertIsNone(_parse_judge_json("not valid json"))

        # Clean report không có vi phạm -> giữ nguyên điểm cao.
        clean_raw = (
            '{"correctness": 5, "faithfulness": 5, "citation_support": 5, '
            '"contradiction_detected": false, "false_premise_accepted": false, '
            '"unsupported_statements": [], "reasoning": "Fully grounded."}'
        )
        clean_parsed = _parse_judge_json(clean_raw)
        self.assertEqual(clean_parsed["correctness"], 5)
        self.assertEqual(clean_parsed["faithfulness"], 5)

        summary = calculate_benchmark_summary([
            {
                "tier": "CLOUD",
                "critic_status": "PASS",
                "latency": 10.0,
                "cost_adaptive": 0.001,
                "cost_pure_cloud": 0.001,
                "judge_correctness": 4,
                "judge_faithfulness": 5,
                "judge_citation_support": 4,
                "judge_contradiction_detected": False,
                "judge_false_premise_accepted": True,
            }
        ])
        self.assertEqual(summary["avg_judge_correctness"], 4.0)
        self.assertEqual(summary["judge_false_premises_accepted_count"], 1)

    def test_deduplicate_claims_overlap_and_numeric_priority(self):
        from src.agents.analyzer import deduplicate_claims

        # Case 1 (LoRA D1): trùng hệt nhau khác dấu câu/format source -> còn 1
        # Case 2 (CCT D7): claim ngắn là tập con của claim dài, ưu tiên giữ bản có số liệu 90%
        raw_claims = [
            {
                "claim": "LoRA reduces the number of trainable parameters by 10,000 times.",
                "evidence": "reduces trainable parameters by 10,000 times",
                "source": "(arXiv:2106.09685, p. 1)",
            },
            {
                "claim": "LoRA reduces the number of trainable parameters by 10,000 times",
                "evidence": "reduces trainable parameters by 10,000 times",
                "source": "[arXiv:2106.09685, p. 1]",
            },
            {
                "claim": "CCT can be quickly trained from scratch on CIFAR-10 using a single NVIDIA 2080Ti GPU.",
                "evidence": "trained quickly on CIFAR-10",
                "source": "[arXiv:2104.05704, p. 1]",
            },
            {
                "claim": "CCT achieves 90% accuracy on CIFAR-10 using a single NVIDIA 2080Ti GPU in under 30 minutes.",
                "evidence": "90% accuracy on CIFAR-10 in under 30 minutes",
                "source": "[arXiv:2104.05704, p. 1]",
            },
        ]
        deduped = deduplicate_claims(raw_claims)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["id"], "C1")
        self.assertEqual(deduped[1]["id"], "C2")
        self.assertIn("90%", deduped[1]["claim"])
        self.assertEqual(deduped[0]["source"], "[arXiv:2106.09685, p. 1]")

    def test_sentence_verifier_catches_hallucinations_and_keeps_grounded(self):
        from src.validation.report_verifier import (
            build_deterministic_evidence_gaps,
            verify_report_sentences,
        )

        claims = [
            {
                "id": "C1",
                "claim": "CCT achieves 90% accuracy on CIFAR-10 using a single NVIDIA 2080Ti GPU in under 30 minutes.",
                "evidence": "CCT can be quickly trained from scratch on small datasets, achieving 90% on CIFAR-10 in under 30 minutes.",
                "source": "[arXiv:2104.05704, p. 1]",
            }
        ]
        evidence = [
            {
                "arxiv_id": "2104.05704",
                "page": 1,
                "text": "Compact Convolutional Transformer achieves 90% accuracy on CIFAR-10 in under 30 minutes on a single NVIDIA 2080Ti GPU.",
            }
        ]
        draft = (
            "# CCT Report\n\n"
            "## Executive Summary\n"
            "CCT achieves 90% accuracy on CIFAR-10 in under 30 minutes on a single NVIDIA 2080Ti GPU [C1]. "
            "This uncited sentence should be dropped immediately.\n\n"
            "## Detailed Comparative Analysis\n"
            "The CCT architecture consists of a transformer-based encoder and a CNN-based decoder [C1]. "
            "It reaches 99.9% accuracy on ImageNet [C1]. "
            "CCT can be trained quickly from scratch on small datasets such as CIFAR-10 [C1].\n"
        )
        ver = verify_report_sentences(draft, claims, evidence, question="Describe CCT for CIFAR-10.")
        self.assertEqual(ver.total_sentences, 5)
        self.assertEqual(ver.kept_sentences, 2)
        self.assertAlmostEqual(ver.grounded_sentence_ratio, 0.4)
        self.assertIn("90% accuracy", ver.verified_summary)
        self.assertNotIn("uncited", ver.verified_summary)
        self.assertNotIn("decoder", ver.verified_analysis)
        self.assertNotIn("99.9%", ver.verified_analysis)
        self.assertIn("from scratch", ver.verified_analysis)

        gaps = build_deterministic_evidence_gaps(["What is the tokenizer?"], ver.dropped)
        self.assertIn("What is the tokenizer?", gaps)
        self.assertIn("excluded", gaps)

    def test_writer_router_post_writer_escalation(self):
        from src.graph.workflow import writer_router

        # LOCAL adaptive với ratio thấp -> escalate Writer lên CLOUD
        self.assertEqual(
            writer_router({
                "routing_mode": "adaptive",
                "model_tier": "LOCAL",
                "critic_status": "PASS",
                "claims": [{"id": "C1", "claim": "x"}],
                "grounded_sentence_ratio": 0.4,
                "writer_escalated": False,
            }),
            "writer_escalate",
        )
        # force_local không bao giờ escalate lên Cloud
        self.assertEqual(
            writer_router({
                "routing_mode": "force_local",
                "model_tier": "LOCAL",
                "critic_status": "PASS",
                "claims": [{"id": "C1", "claim": "x"}],
                "grounded_sentence_ratio": 0.2,
                "writer_escalated": False,
            }),
            "cache_save",
        )
        # Grounded ratio >= 0.65 -> đi thẳng cache_save
        self.assertEqual(
            writer_router({
                "routing_mode": "adaptive",
                "model_tier": "LOCAL",
                "critic_status": "PASS",
                "claims": [{"id": "C1", "claim": "x"}],
                "grounded_sentence_ratio": 0.85,
                "writer_escalated": False,
            }),
            "cache_save",
        )

    def test_hybrid_mmr_promotes_method_pages_and_diversity(self):
        from src.retrieval.retriever import rerank_hybrid_mmr

        candidates = [
            {
                "chunk_id": "p1_a",
                "arxiv_id": "2104.05704",
                "page": 1,
                "score": 0.72,
                "text": "Compact Convolutional Transformer achieves high accuracy on CIFAR-10 in under 30 minutes.",
            },
            {
                "chunk_id": "p1_b",
                "arxiv_id": "2104.05704",
                "page": 1,
                "score": 0.71,
                "text": "Compact Convolutional Transformer trains quickly on small datasets like CIFAR-10.",
            },
            {
                "chunk_id": "p3_method",
                "arxiv_id": "2104.05704",
                "page": 3,
                "score": 0.68,
                "text": "Section 3 Method and Architecture: CCT replaces patch embedding with a convolutional tokenizer and uses sequence pooling instead of a class token.",
            },
            {
                "chunk_id": "p10_refs",
                "arxiv_id": "2104.05704",
                "page": 10,
                "score": 0.69,
                "text": "References [1] Vaswani et al. (2017) [2] Dosovitskiy et al. (2020) [3] Touvron et al. (2021) [4] He et al. (2016).",
            },
        ]
        ranked = rerank_hybrid_mmr(
            candidates,
            query="Describe the architecture convolutional tokenizer sequence pooling of Compact Convolutional Transformer",
            top_k=2,
        )
        ids = [c["chunk_id"] for c in ranked]
        self.assertIn("p3_method", ids)
        self.assertNotIn("p10_refs", ids)
        # Không bị 2 chunk cùng trang 1 chiếm hết top-2
        self.assertEqual(len({c["page"] for c in ranked}), 2)

    def test_infer_arxiv_publication_date_fixes_jan_first_placeholder(self):
        from src.research.openalex import infer_arxiv_publication_date

        # Luôn trích YYYY-MM nhất quán từ mã arXiv YYMM.NNNNN (tránh lẫn ngày bản sửa / -01-01)
        self.assertEqual(infer_arxiv_publication_date("2305.14314", "2023-01-01"), "2023-05")
        self.assertEqual(infer_arxiv_publication_date("2205.14135", "2022"), "2022-05")
        self.assertEqual(infer_arxiv_publication_date("2106.09685", "2022-04-25"), "2021-06")
        self.assertEqual(infer_arxiv_publication_date("2210.17323", "2023-05-01"), "2022-10")
        self.assertEqual(infer_arxiv_publication_date("2401.04088", ""), "2024-01")

    def test_verifier_preserves_normal_prose_and_negative_gap_statements(self):
        from src.validation.report_verifier import verify_report_sentences

        claims = [
            {
                "id": "C1",
                "claim": "QLoRA uses 4-bit NormalFloat quantization and paged optimizers to fine-tune a 65B model on a single GPU.",
                "evidence": "4-bit NormalFloat quantization and paged optimizers",
                "source": "[arXiv:2305.14314, p. 1]",
            }
        ]
        evidence = [
            {
                "arxiv_id": "2305.14314",
                "page": 1,
                "text": "QLoRA uses 4-bit NormalFloat quantization and paged optimizers to fine-tune a 65B model on a single GPU.",
            }
        ]
        draft = (
            "# QLoRA Report\n\n"
            "## Executive Summary\n"
            "QLoRA employs 4-bit NormalFloat quantization alongside paged optimizers, thereby enabling fine-tuning on a single GPU [C1]. "
            "The retrieved chunks do not contain latency benchmarks on mobile devices.\n\n"
            "## Detailed Comparative Analysis\n"
            "QLOAR introduces a typo acronym that must be caught [C1].\n"
        )
        ver = verify_report_sentences(draft, claims, evidence, question="How does QLoRA work?")
        self.assertIn("alongside paged optimizers", ver.verified_summary)
        self.assertIn("do not contain latency benchmarks", ver.verified_summary)
        self.assertNotIn("QLOAR", ver.verified_analysis)

    def test_pre_writer_abstention_gate_blocks_missing_distinctive_entity(self):
        from src.agents.writer import writer_node
        from src.evaluation.metrics import detect_abstention

        res = writer_node({
            "question": "Summarize the paper 'HyperLoRA-X: Quantum-Entangled Adapters for LLMs'.",
            "papers": [{"arxiv_id": "1905.10876", "title": "Expressibility of Quantum Circuits", "abstract": "Quantum circuits"}],
            "evidence": [{"arxiv_id": "1905.10876", "text": "Quantum circuits expressibility."}],
            "claims": [{"id": "C1", "claim": "Quantum circuits are expressive.", "source": "[arXiv:1905.10876, p. 1]"}],
            "analysis": "Some analysis",
            "critic_status": "FAIL",
            "critic_hard_failures": ["MISSING_KEY_TERMS: ['HyperLoRA-X']"],
        })
        self.assertEqual(res["claims"], [])
        self.assertTrue(detect_abstention(res["report"], "", "FAIL"))
        self.assertNotIn("1905.10876", res["report"])

    def test_rrf_paper_prior_prefers_foundational_paper_over_secondary(self):
        from src.retrieval.retriever import rerank_hybrid_mmr

        candidates = [
            {
                "chunk_id": "sec_1",
                "arxiv_id": "2201.00001",
                "page": 2,
                "score": 0.71,
                "text": "StableMoE proposes a stable routing strategy for Mixture of Experts models.",
            },
            {
                "chunk_id": "orig_1",
                "arxiv_id": "2101.03961",
                "page": 3,
                "score": 0.70,
                "text": "Switch Transformer simplifies Mixture of Experts routing by routing each token to a single top-1 expert.",
            },
        ]
        priors = {
            "2201.00001": {"cited_by_count": 30, "abstract_similarity": 0.60},
            "2101.03961": {"cited_by_count": 5000, "abstract_similarity": 0.72},
        }
        ranked = rerank_hybrid_mmr(
            candidates,
            query="How does Switch Transformer route experts in Mixture of Experts?",
            top_k=1,
            paper_priors=priors,
        )
        self.assertEqual(ranked[0]["arxiv_id"], "2101.03961")

    def test_deduplicate_claims_strips_not_covered_meta_claims(self):
        from src.agents.analyzer import deduplicate_claims

        raw = [
            {
                "claim": "NOT COVERED IN RETRIEVED EVIDENCE: None of the chunks mention HyperLoRA-X.",
                "evidence": "None",
                "source": "[arXiv:1905.10876, p. 1]",
            }
        ]
        self.assertEqual(deduplicate_claims(raw), [])

    def test_critic_flags_unsupported_absolutist_qualifier_and_allows_negation(self):
        papers = [{"arxiv_id": "2106.09685"}]
        evidence = [{"text": "LoRA freezes the pretrained weights and optimizes rank decomposition matrices."}]

        bad_claims = [{
            "claim": "LoRA permanently modifies the base model weights during training.",
            "evidence": "LoRA freezes the pretrained weights",
            "source": "[arXiv:2106.09685, p. 1]",
        }]
        bad_errors = validate_analysis_deterministically("analysis [arXiv:2106.09685, p. 1]", bad_claims, papers, evidence)
        self.assertTrue(any("UNSUPPORTED_QUALIFIER" in e for e in bad_errors))

        good_claims = [{
            "claim": "LoRA does not permanently modify the base model weights because pretrained weights stay frozen.",
            "evidence": "LoRA freezes the pretrained weights",
            "source": "[arXiv:2106.09685, p. 1]",
        }]
        good_errors = validate_analysis_deterministically("analysis [arXiv:2106.09685, p. 1]", good_claims, papers, evidence)
        self.assertFalse(any("UNSUPPORTED_QUALIFIER" in e for e in good_errors))

    def test_rrf_balances_top_two_strong_papers_without_boosting_filler(self):
        from src.retrieval.retriever import rerank_hybrid_mmr

        candidates = [
            {"chunk_id": "a1", "arxiv_id": "2101.00001", "page": 1, "score": 0.80, "text": "Method A routing mechanism detail one."},
            {"chunk_id": "a2", "arxiv_id": "2101.00001", "page": 2, "score": 0.79, "text": "Method A routing mechanism detail two."},
            {"chunk_id": "a3", "arxiv_id": "2101.00001", "page": 3, "score": 0.78, "text": "Method A routing mechanism detail three."},
            {"chunk_id": "a4", "arxiv_id": "2101.00001", "page": 4, "score": 0.77, "text": "Method A routing mechanism detail four."},
            {"chunk_id": "b1", "arxiv_id": "2401.00002", "page": 1, "score": 0.73, "text": "Method B routing mechanism comparison."},
            {"chunk_id": "b2", "arxiv_id": "2401.00002", "page": 2, "score": 0.72, "text": "Method B routing architecture summary."},
            {"chunk_id": "filler", "arxiv_id": "9999.00003", "page": 1, "score": 0.74, "text": "Unrelated filler paper on routing."},
        ]
        priors = {
            "2101.00001": {"cited_by_count": 3000, "abstract_similarity": 0.75},
            "2401.00002": {"cited_by_count": 1500, "abstract_similarity": 0.72},
            "9999.00003": {"cited_by_count": 10, "abstract_similarity": 0.45},
        }
        ranked = rerank_hybrid_mmr(
            candidates,
            query="Compare Method A and Method B routing mechanisms",
            top_k=5,
            paper_priors=priors,
        )
        ranked_aids = [c["arxiv_id"] for c in ranked]
        self.assertIn("2101.00001", ranked_aids)
        self.assertIn("2401.00002", ranked_aids)
        self.assertNotIn("9999.00003", ranked_aids)

    def test_judge_json_regex_fallback_on_unescaped_quotes(self):
        from src.evaluation.judges import _parse_judge_json

        malformed = (
            '```json\n'
            '{\n'
            '  "correctness": 4,\n'
            '  "faithfulness": 5,\n'
            '  "citation_support": 5,\n'
            '  "answer_relevance": 4,\n'
            '  "contradiction_detected": false,\n'
            '  "false_premise_accepted": false,\n'
            '  "unsupported_statements": [],\n'
            '  "reasoning": "The report explains "top-1 routing" cleanly and cites correctly."\n'
            '}\n'
            '```'
        )
        parsed = _parse_judge_json(malformed)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["correctness"], 4)
        self.assertEqual(parsed["faithfulness"], 5)
        self.assertEqual(parsed["citation_support"], 5)
        self.assertEqual(parsed["answer_relevance"], 4)
        self.assertFalse(parsed["contradiction_detected"])
        self.assertFalse(parsed["false_premise_accepted"])
        self.assertIn("top-1 routing", parsed["reasoning"])

    def test_planner_preserves_mid_sentence_proper_nouns_and_acronyms(self):
        from src.agents.planner import _parse_planner_response

        q = "How does shifted-window attention in Swin reduce complexity compared to global attention in ViT?"
        raw = "### SEARCH QUERIES\nshifted window attention\n### KEY TERMS\nshifted-window attention\nglobal attention"
        _, key_terms = _parse_planner_response(raw, q)
        self.assertIn("Swin", key_terms)
        self.assertIn("ViT", key_terms)

    def test_early_abstention_gate_triggers_on_unmatched_distinctive_entity(self):
        from src.agents.searcher import has_unmatched_distinctive_entity

        papers = [{"title": "LoRA: Low-Rank Adaptation", "abstract": "Low-rank adapters for LLMs."}]
        evidence = [{"text": "LoRA freezes pretrained weights."}]

        # Near-miss fabricated identifiers must trigger early abstention
        self.assertTrue(
            has_unmatched_distinctive_entity(
                "Explain how FlashAttention-9 achieves O(log N) attention using quantum tiling.",
                papers,
                evidence,
            )
        )
        self.assertTrue(
            has_unmatched_distinctive_entity(
                "Summarize the paper 'HyperLoRA-X: Quantum-Entangled Adapters for LLMs'.",
                papers,
                evidence,
            )
        )
        # Real matched identifier (CIFAR-10 present in papers) must NOT trigger
        self.assertEqual(
            has_unmatched_distinctive_entity(
                "Describe the architecture of CCT for CIFAR-10.",
                [{"title": "Compact Transformers", "abstract": "Evaluated on CIFAR-10."}],
                evidence,
            ),
            [],
        )

    def test_analyzer_and_critic_reject_verbatim_fragments_and_missing_entity(self):
        from src.agents.analyzer import _parse_claims

        long_dump = "This " + ("verbatim copied sentence from pdf chunk " * 14) + "."
        raw = (
            "### VERIFIED CLAIMS\n"
            "- CLAIM: amount of computation. Specifically, we accelerate inference.\n"
            "  EVIDENCE: amount of computation.\n"
            "  SOURCE: [arXiv:2211.17192, p. 1]\n\n"
            f"- CLAIM: {long_dump}\n"
            "  EVIDENCE: chunk dump\n"
            "  SOURCE: [arXiv:2211.17192, p. 1]\n\n"
            "- CLAIM: Switch Transformer routes each token to a single expert.\n"
            "  EVIDENCE: routes each token to a single expert\n"
            "  SOURCE: [arXiv:2101.03961, p. 3]\n"
        )
        claims = _parse_claims(raw)
        self.assertEqual(len(claims), 1)
        self.assertIn("Switch Transformer", claims[0]["claim"])

        # Critic rejects unparaphrased boilerplate/unbalanced-quote claims and missing comparative entity
        papers = [{"arxiv_id": "2101.03961"}, {"arxiv_id": "2401.04088"}]
        evidence = [
            {"text": "Switch Transformer routes to one expert while Mixtral routes each token to two experts."}
        ]
        malformed_claims = [
            {
                "claim": 'The paper states, "Switch Transformer routes each token to one expert.',
                "evidence": "routes each token to one expert",
                "source": "[arXiv:2101.03961, p. 3]",
            }
        ]
        errors = validate_analysis_deterministically(
            "Switch Transformer [arXiv:2101.03961, p. 3]",
            malformed_claims,
            papers,
            evidence,
            key_terms=["Switch Transformer", "Mixtral"],
        )
        self.assertTrue(any("MALFORMED_FRAGMENT" in e for e in errors))
        self.assertTrue(any("MISSING_ENTITY_IN_CLAIMS" in e and "Mixtral" in e for e in errors))

    def test_verifier_allows_common_hyphen_compounds_and_cleans_dangling_opener(self):
        from src.validation.report_verifier import verify_report_sentences

        claims = [
            {
                "id": "C1",
                "claim": "FlashAttention reduces memory accesses because attention is memory bound on GPUs.",
                "evidence": "attention is memory bound and requires multi-head computation",
                "source": "[arXiv:2205.14135, p. 2]",
            }
        ]
        evidence = [
            {
                "arxiv_id": "2205.14135",
                "page": 2,
                "text": "Standard attention is memory bound and runs across multiple heads, so memory reduction improves runtime.",
            }
        ]
        draft = (
            "# FlashAttention Report\n\n"
            "## Executive Summary\n"
            "FlashAttention reaches 99% accuracy on ImageNet [C1]. "
            "Specifically, FlashAttention exploits memory-reduction techniques for memory-bound multi-head attention [C1].\n\n"
            "## Detailed Comparative Analysis\n"
            "FlashAttention addresses memory-bound workloads [C1].\n"
        )
        ver = verify_report_sentences(draft, claims, evidence, question="What problem does FlashAttention solve?")
        self.assertNotIn("99%", ver.verified_summary)
        self.assertTrue(ver.verified_summary.startswith("FlashAttention exploits memory-reduction"))
        self.assertIn("memory-bound multi-head", ver.verified_summary)


if __name__ == "__main__":
    unittest.main()
