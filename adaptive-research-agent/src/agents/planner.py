from pathlib import Path
import re

from src.graph.state import ResearchState
from src.models.local import get_local_model
from src.research.entity_extractor import extract_key_phrases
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
    """Parse search sub-queries and question-grounded key terms from Planner output."""
    sub_questions: list[str] = []
    key_terms: list[str] = []

    if "### KEY TERMS" in content.upper() or "### SEARCH QUERIES" in content.upper():
        parts = re.split(r"###\s*(?:KEY\s*TERMS|SEARCH\s*QUERIES)", content, flags=re.IGNORECASE)
        if len(parts) >= 2:
            sub_questions = [
                re.sub(r"^[0-9.\-* ]+", "", line).strip()
                for line in parts[1].strip().split("\n")
                if line.strip() and not line.strip().startswith("#") and len(line.strip()) > 4
            ]
        if len(parts) >= 3:
            key_terms = [
                re.sub(r"^[0-9.\-* \"']+", "", line).strip(" \"'")
                for line in parts[2].strip().split("\n")
                if line.strip() and not line.strip().startswith("#") and len(line.strip()) > 2
            ]
    else:
        sub_questions = [
            re.sub(r"^[0-9.\-* ]+", "", line).strip()
            for line in content.strip().split("\n")
            if line.strip() and not line.strip().startswith("#") and len(line.strip()) > 5
        ]

    sub_questions = [q for q in sub_questions if len(q) > 4][:3]

    # Preserve quoted titles, hyphenated identifiers, and mid-sentence proper nouns verbatim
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

    hyphen_lower = [h.lower() for h in hyphen_ids]
    quoted_lower = [q.lower() for q in quoted_phrases]
    proper_entities: list[str] = []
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
        if not any(t.lower() != h and h.startswith(t.lower() + "-") for h in hyphen_lower)
    ]

    merged_terms: list[str] = []
    seen_lower: set[str] = set()
    for t in quoted_phrases + hyphen_ids + proper_entities + filtered_grounded:
        k = t.strip().lower()
        if k and k not in seen_lower:
            seen_lower.add(k)
            merged_terms.append(t.strip())

    key_terms = merged_terms[:5] or extract_key_phrases(question)
    return sub_questions, key_terms


def planner_node(state: ResearchState) -> dict:
    """Decompose the research question into sub-queries and grounded key terms."""
    question = state.get("question", "")
    prompt = PLANNER_PROMPT_TEMPLATE.format(question=question)

    try:
        llm = get_local_model(temperature=0.2)
        response = llm.invoke(prompt)
        sub_questions, key_terms = _parse_planner_response(response.content, question)
    except Exception as e:
        print(f"[Planner] LLM invocation failed: {e}. Falling back to deterministic extraction.")
        sub_questions = [question]
        key_terms = extract_key_phrases(question)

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
