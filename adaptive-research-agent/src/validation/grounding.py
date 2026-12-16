from dataclasses import dataclass, field
import re

from src.research.arxiv import cosine_similarity
from src.retrieval.embeddings import embed_query

DEFAULT_COVERAGE_THRESHOLD = 0.40
HARD_FAIL_COVERAGE = 0.50


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\- ]", " ", (s or "").lower())


def term_in_text(term: str, text: str) -> bool:
    """Match phrase verbatim, collapsed without hyphens/spaces, or by all constituent tokens."""
    t, x = _norm(term).strip(), _norm(text)
    if not t or not x:
        return False
    if t in x:
        return True
    t_compact = re.sub(r"[\-\s]+", "", t)
    x_compact = re.sub(r"[\-\s]+", "", x)
    if len(t_compact) >= 4 and t_compact in x_compact:
        return True
    t_spaced = t.replace("-", " ")
    x_spaced = x.replace("-", " ")
    if t_spaced in x_spaced:
        return True
    toks = [w for w in t_spaced.split() if len(w) > 2]
    return bool(toks) and all(w in x_spaced for w in toks)


@dataclass
class Verdict:
    passed: bool
    status: str = "PASS"  # "PASS" | "PARTIAL_PASS" | "FAIL" | "INFRA_ERROR"
    issues: list[str] = field(default_factory=list)
    hard_issues: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    uncovered_subqs: list[str] = field(default_factory=list)
    coverage: float = 1.0
    embedding_error: bool = False


def _measure_subquestion_coverage(
    sub_questions: list[str],
    claims: list[dict],
    cov_thr: float,
) -> tuple[list[str], float]:
    """Compute semantic coverage of extracted claims over decomposed sub-questions."""
    if not sub_questions:
        return [], 1.0

    claim_vecs = [embed_query(c.get("claim", "")) for c in claims if c.get("claim")]
    if not claim_vecs:
        return [q for q in sub_questions if q.strip()], 0.0

    uncovered: list[str] = []
    total = 0
    for q in sub_questions:
        if not q.strip():
            continue
        total += 1
        qv = embed_query(q)
        max_sim = max(cosine_similarity(qv, cv) for cv in claim_vecs)
        if max_sim < cov_thr:
            uncovered.append(q)

    coverage = ((total - len(uncovered)) / total) if total else 1.0
    return uncovered, round(coverage, 4)


def validate_grounding(
    key_terms: list[str],
    sub_questions: list[str],
    claims: list[dict],
    evidence: list[dict],
    cov_thr: float = DEFAULT_COVERAGE_THRESHOLD,
) -> Verdict:
    """Check key-term presence, entity injection, and semantic sub-question coverage."""
    v = Verdict(passed=False, status="FAIL", coverage=0.0)

    if not evidence or not claims:
        v.hard_issues.append("NO_EVIDENCE_OR_CLAIMS: Evidence pool or claims list is empty.")
        v.issues.extend(v.hard_issues)
        v.missing_terms = list(key_terms or [])
        v.uncovered_subqs = list(sub_questions or [])
        return v

    all_evidence_text = " ".join([e.get("text", "") for e in evidence])

    clean_key_terms = [t.strip() for t in (key_terms or []) if len(t.strip()) > 3]
    v.missing_terms = [t for t in clean_key_terms if not term_in_text(t, all_evidence_text)]

    for c in claims:
        c_text = c.get("claim", "")
        c_ev = c.get("evidence", "")
        for t in clean_key_terms:
            if term_in_text(t, c_text) and not term_in_text(t, c_ev) and not term_in_text(t, all_evidence_text):
                v.hard_issues.append(
                    f"ENTITY_INJECTION: Term '{t}' injected in claim without evidence support: '{c_text[:60]}...'"
                )

    for attempt in range(2):
        try:
            uncovered, coverage = _measure_subquestion_coverage(sub_questions or [], claims, cov_thr)
            v.uncovered_subqs = uncovered
            v.coverage = coverage
            break
        except Exception as e:
            if attempt == 1:
                v.embedding_error = True
                v.issues.append(f"GROUNDING_EMBEDDING_ERROR: Failed computing embedding coverage: {e}")

    if not v.embedding_error and v.coverage < HARD_FAIL_COVERAGE:
        v.hard_issues.append(
            f"LOW_SUBQUESTION_COVERAGE: Only {v.coverage:.0%} sub-questions covered (minimum {HARD_FAIL_COVERAGE:.0%})."
        )

    if v.missing_terms:
        v.hard_issues.append(f"MISSING_KEY_TERMS: Missing core terms in retrieved documents: {v.missing_terms}")

    v.issues = list(v.hard_issues) + [i for i in v.issues if i.startswith("GROUNDING_EMBEDDING_ERROR")]
    if v.uncovered_subqs and v.coverage >= HARD_FAIL_COVERAGE:
        v.issues.append(f"UNCOVERED_SUBQUESTIONS: {len(v.uncovered_subqs)} uncovered sub-question(s): {v.uncovered_subqs[:2]}")

    if v.hard_issues:
        v.status = "FAIL"
    elif v.embedding_error:
        v.status = "INFRA_ERROR"
    elif v.uncovered_subqs:
        v.status = "PARTIAL_PASS"
    else:
        v.status = "PASS"

    v.passed = v.status == "PASS"
    return v
