import re
from pathlib import Path
from src.graph.state import ResearchState
from src.models.local import get_local_model
from src.research.entity_extractor import extract_key_phrases, extract_technical_entities
from src.validation.grounding import term_in_text

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "planner.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    PLANNER_PROMPT_TEMPLATE = f.read()


_PLANNER_STOP_PROPER = {
    "How", "What", "Why", "When", "Where", "Which", "Who",
    "Compare", "Contrast", "Describe", "Explain", "Summarize", "Analyze", "Discuss",
    "The", "This", "That", "These", "Those", "Paper", "Model", "Models",
    "Method", "Methods", "System", "Using", "Large", "Small", "Single", "Multi",
    "LLM", "LLMs", "GPU", "CPU", "PDF",
}


def _parse_planner_response(content: str, question: str) -> tuple[list[str], list[str]]:
    """Tách danh sách sub_questions và key_terms từ output của Planner."""
    sub_questions = []
    key_terms = []

    # Tách theo section nếu model tuân thủ format
    if "### KEY TERMS" in content.upper() or "### SEARCH QUERIES" in content.upper():
        parts = re.split(r"###\s*(?:KEY\s*TERMS|SEARCH\s*QUERIES)", content, flags=re.IGNORECASE)
        if len(parts) >= 2:
            query_lines = parts[1].strip().split("\n")
            sub_questions = [
                re.sub(r"^[0-9.\-* ]+", "", l).strip()
                for l in query_lines
                if l.strip() and not l.strip().startswith("#") and len(l.strip()) > 4
            ]
        if len(parts) >= 3:
            term_lines = parts[2].strip().split("\n")
            key_terms = [
                re.sub(r"^[0-9.\-* \"']+", "", l).strip(" \"'")
                for l in term_lines
                if l.strip() and not l.strip().startswith("#") and len(l.strip()) > 2
            ]
    else:
        raw_lines = content.strip().split("\n")
        sub_questions = [
            re.sub(r"^[0-9.\-* ]+", "", l).strip()
            for l in raw_lines
            if l.strip() and not l.strip().startswith("#") and len(l.strip()) > 5
        ]

    sub_questions = [q for q in sub_questions if len(q) > 4][:3]

    # Bảo toàn nguyên vẹn các tiêu đề/cụm nằm trong nháy đơn hoặc nháy kép (VD: 'HyperLoRA-X: ...')
    # và các định danh có gạch nối (VD: HyperLoRA-X) để LLM không cắt mất hậu tố quan trọng.
    quoted_phrases = [
        m.strip()
        for m in re.findall(r"['\"]([^'\"]{4,120})['\"]", question)
        if m.strip()
    ]
    hyphen_ids = [
        m.strip()
        for m in re.findall(r"\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9]+\b", question)
        if any(ch.isupper() for ch in m)
    ]

    # Retain mid-sentence proper nouns and acronyms (e.g. Swin, ViT, DPO) so small local models don't drop them.
    hyphen_lower = [h.lower() for h in hyphen_ids]
    quoted_lower = [q.lower() for q in quoted_phrases]
    proper_entities = []
    for m in re.finditer(r"\b(?:[A-Z]{2,}[a-z0-9]*|[A-Z][a-z]+[A-Z][a-zA-Z0-9]*|[A-Z][a-z]{2,})\b", question):
        if m.start() <= 0:
            continue
        tok = m.group(0).strip()
        if tok in _PLANNER_STOP_PROPER:
            continue
        tok_low = tok.lower()
        if any(tok_low in q for q in quoted_lower):
            continue
        if any(h.startswith(tok_low + "-") or tok_low == h for h in hyphen_lower):
            continue
        proper_entities.append(tok)

    grounded_terms = [t for t in key_terms if term_in_text(t, question)]

    filtered_grounded = [
        t for t in grounded_terms
        if not any(
            t.lower() != h and h.startswith(t.lower() + "-")
            for h in hyphen_lower
        )
    ]

    merged_terms: list[str] = []
    seen_lower: set[str] = set()
    for t in quoted_phrases + hyphen_ids + proper_entities + filtered_grounded:
        k = t.strip().lower()
        if k and k not in seen_lower:
            seen_lower.add(k)
            merged_terms.append(t.strip())

    key_terms = merged_terms[:5]

    # Fallback tự động trích xuất key_terms từ câu hỏi bằng thuật toán n-gram nếu model chưa output
    if not key_terms:
        key_terms = extract_key_phrases(question)

    return sub_questions, key_terms


def planner_node(state: ResearchState) -> dict:
    """Agent nhận câu hỏi từ state và sinh ra 3 search queries kèm key_terms."""
    question = state.get("question", "")

    prompt = PLANNER_PROMPT_TEMPLATE.format(question=question)

    try:
        llm = get_local_model(temperature=0.2)
        response = llm.invoke(prompt)
        sub_questions, key_terms = _parse_planner_response(response.content, question)
    except Exception as e:
        print(f"[Planner] LLM invocation failed: {e}. Fallback sang trích xuất tất định.")
        sub_questions = [question]
        key_terms = extract_key_phrases(question)

    # Đảm bảo key_terms luôn có ít nhất 1 cụm thực thể cốt lõi
    if not key_terms:
        key_terms = extract_key_phrases(question)

    print(f"\n[Planner] Generated {len(sub_questions)} search queries & {len(key_terms)} key terms:")
    for i, q in enumerate(sub_questions, 1):
        print(f"  Query {i}: {q}")
    print(f"  Key terms: {key_terms}")

    return {
        "sub_questions": sub_questions,
        "key_terms": key_terms,
    }


if __name__ == "__main__":
    test_state = {"question": "Architectural specifications, patch projection methods, and hyperparameters of Compact Vision Transformers for small-scale datasets like CIFAR-10"}
    result = planner_node(test_state)
    print(result)
