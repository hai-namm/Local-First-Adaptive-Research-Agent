import re

from src.research.entity_extractor import extract_key_phrases

REASONING_KEYWORDS = [
    "compare", "contrast", "trade-off", "tradeoff", "versus", "vs",
    "difference", "benchmark", "efficiency", "mechanism", "quantization",
    "scalability", "limitation", "privacy", "architectural", "mathematical",
    "so sánh", "đánh giá", "tối ưu", "cơ chế", "hiệu năng", "khác biệt",
]


def extract_question_features(question: str, evidence: list[dict] = None) -> dict:
    """Extract quantitative question features (reasoning cues, entity count, length, context)."""
    clean_q = question.lower()
    word_count = len(re.findall(r"\w+", clean_q))

    matched_reasoning = [kw for kw in REASONING_KEYWORDS if kw in clean_q]
    reasoning_score = min(len(matched_reasoning) / 3.0, 1.0)

    matched_entities = extract_key_phrases(question)
    entity_score = min(len(matched_entities) / 3.0, 1.0)

    evidence_count = len(evidence) if evidence else 0
    total_evidence_chars = sum(len(e.get("text", "")) for e in evidence) if evidence else 0

    return {
        "word_count": word_count,
        "reasoning_matches": matched_reasoning,
        "reasoning_score": round(reasoning_score, 3),
        "matched_entities": matched_entities,
        "entity_score": round(entity_score, 3),
        "evidence_count": evidence_count,
        "total_evidence_chars": total_evidence_chars,
    }
