from dataclasses import dataclass, field
import re
from src.research.arxiv import cosine_similarity
from src.retrieval.embeddings import embed_query

# Ngưỡng similarity tối thiểu để coi một sub-question là đã được claim trả lời.
DEFAULT_COVERAGE_THRESHOLD = 0.40
# Dưới 50% sub-question được cover là lỗi nội dung nghiêm trọng (hard FAIL).
HARD_FAIL_COVERAGE = 0.50


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\- ]", " ", (s or "").lower())


def term_in_text(term: str, text: str) -> bool:
    """
    Cụm xuất hiện nguyên văn, dạng bỏ gạch nối (fine-tuning == finetuning),
    hoặc mọi token quan trọng của cụm đều có trong text.
    """
    t, x = _norm(term).strip(), _norm(text)
    if not t or not x:
        return False
    if t in x:
        return True
    # Xử lý biến thể gạch nối/ghép từ: "fine-tuning" <-> "finetuning", "low-rank" <-> "low rank"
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
    # passed chỉ True khi status == "PASS" (PARTIAL_PASS vẫn còn gap).
    passed: bool
    status: str = "PASS"  # "PASS" | "PARTIAL_PASS" | "FAIL" | "INFRA_ERROR"
    issues: list[str] = field(default_factory=list)
    hard_issues: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)   # Dùng cho vòng lặp re-search
    uncovered_subqs: list[str] = field(default_factory=list)
    coverage: float = 1.0
    embedding_error: bool = False


def _measure_subquestion_coverage(
    sub_questions: list[str],
    claims: list[dict],
    cov_thr: float,
) -> tuple[list[str], float]:
    """
    Đo coverage ngữ nghĩa của claims đối với từng sub-question.
    Trả về (uncovered_subqs, coverage_fraction).

    Embedding lỗi không được coi là PASS im lặng: raise để caller phân loại INFRA_ERROR.
    """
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
    """
    Bộ kiểm tra Grounding tất định & đa miền (Deterministic & Domain-Agnostic):
    1. Thiếu bằng chứng / claims -> FAIL.
    2. Missing Key Terms / Entity Injection -> FAIL (lỗi nội dung nghiêm trọng).
    3. Sub-question Coverage:
       - < 50% coverage       -> FAIL (thiếu dữ liệu cốt lõi).
       - 50% .. < 100%        -> PARTIAL_PASS (đủ ý chính, còn gap phụ -> Writer).
       - 100%                 -> PASS.
    4. Embedding lỗi -> INFRA_ERROR (không phải lỗi nội dung, không escalate Cloud).
    """
    v = Verdict(passed=False, status="FAIL", coverage=0.0)

    if not evidence or not claims:
        v.hard_issues.append("NO_EVIDENCE_OR_CLAIMS: Kho tài liệu hoặc danh sách luận điểm trống.")
        v.issues.extend(v.hard_issues)
        v.missing_terms = list(key_terms or [])
        v.uncovered_subqs = list(sub_questions or [])
        return v

    all_evidence_text = " ".join([e.get("text", "") for e in evidence])

    # 1. Key term nào của câu hỏi hoàn toàn vắng trong toàn bộ evidence?
    clean_key_terms = [t.strip() for t in (key_terms or []) if len(t.strip()) > 3]
    v.missing_terms = [t for t in clean_key_terms if not term_in_text(t, all_evidence_text)]

    # 2. Entity injection: Claim nhắc đến key term nhưng đoạn trích dẫn không hề có
    for c in claims:
        c_text = c.get("claim", "")
        c_ev = c.get("evidence", "")

        for t in clean_key_terms:
            if term_in_text(t, c_text) and not term_in_text(t, c_ev) and not term_in_text(t, all_evidence_text):
                v.hard_issues.append(
                    f"ENTITY_INJECTION: Thuật ngữ '{t}' được gán vào claim nhưng không có "
                    f"trong bằng chứng: '{c_text[:60]}...'"
                )

    # 3. Sub-question coverage
    try:
        for attempt in range(2):
            try:
                uncovered, coverage = _measure_subquestion_coverage(
                    sub_questions or [], claims, cov_thr
                )
                v.uncovered_subqs = uncovered
                v.coverage = coverage
                break
            except Exception as e:
                if attempt == 1:
                    v.embedding_error = True
                    v.issues.append(
                        f"GROUNDING_EMBEDDING_ERROR: Không thể đo coverage bằng embedding: {e}"
                    )
    except Exception:
        v.embedding_error = True

    if not v.embedding_error and v.coverage < HARD_FAIL_COVERAGE:
        v.hard_issues.append(
            f"LOW_SUBQUESTION_COVERAGE: Chỉ {v.coverage:.0%} câu hỏi con được trả lời "
            f"(yêu cầu tối thiểu {HARD_FAIL_COVERAGE:.0%})."
        )

    if v.missing_terms:
        v.hard_issues.append(
            f"MISSING_KEY_TERMS: Các thuật ngữ cốt lõi vắng bóng trong tài liệu: {v.missing_terms}"
        )

    v.issues = list(v.hard_issues) + [
        issue for issue in v.issues if issue.startswith("GROUNDING_EMBEDDING_ERROR")
    ]
    if v.uncovered_subqs and v.coverage >= HARD_FAIL_COVERAGE:
        v.issues.append(
            f"UNCOVERED_SUBQUESTIONS: Còn {len(v.uncovered_subqs)} khía cạnh chưa được trả lời: "
            f"{v.uncovered_subqs[:2]}"
        )

    # 4. Phân loại trạng thái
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
