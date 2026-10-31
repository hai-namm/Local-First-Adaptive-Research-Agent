from pathlib import Path
import re

from src.graph.state import ResearchState
from src.models.local import get_local_model

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "critic.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    CRITIC_PROMPT_TEMPLATE = f.read()


def validate_analysis_deterministically(
    analysis: str,
    claims: list[dict],
    papers: list[dict],
    evidence: list[dict],
) -> list[str]:
    """
    Bộ kiểm tra lỗi tất định (Deterministic Validator) bằng code Python:
    1. Kiểm tra có evidence không.
    2. Kiểm tra có claims không.
    3. Kiểm tra trích dẫn bịa (cited IDs không nằm trong tập papers hiện tại).
    4. Kiểm tra semantic mismatch từ khóa cốt lõi giữa Claim và Evidence.
    """
    errors = []

    # 1. Kiểm tra bằng chứng rỗng
    if not evidence or "INSUFFICIENT_EVIDENCE" in analysis:
        errors.append("NO_EVIDENCE: Không tìm thấy tài liệu phù hợp từ arXiv để đối chiếu.")
        return errors

    # 2. Kiểm tra không có claims
    if not claims:
        errors.append("NO_CLAIMS: Không trích xuất được bất kỳ luận điểm có cấu trúc nào.")
        return errors

    valid_arxiv_ids = {p.get("arxiv_id") for p in papers if p.get("arxiv_id")}
    cited_ids = set(re.findall(r"(\d{4}\.\d{4,5})", analysis))

    # 3. Kiểm tra arXiv ID bịa
    hallucinated_ids = cited_ids - valid_arxiv_ids
    if hallucinated_ids:
        errors.append(f"HALLUCINATED_ARXIV_IDS: Bịa ra các mã arXiv ID không có trong tài liệu: {hallucinated_ids}")

    # 4. Kiểm tra từng claim
    evidence_full_text = " ".join([e.get("text", "") for e in evidence]).lower()

    for idx, c in enumerate(claims, 1):
        src = c.get("source", "")
        c_ids = set(re.findall(r"(\d{4}\.\d{4,5})", src))
        if not c_ids:
            errors.append(f"CLAIM_{idx}_MISSING_SOURCE: Luận điểm '{c.get('claim', '')[:40]}' thiếu trích dẫn [arXiv:..., p. ...].")
        elif not c_ids.issubset(valid_arxiv_ids):
            errors.append(f"CLAIM_{idx}_INVALID_SOURCE: Luận điểm trích dẫn nguồn không có thực: {c_ids - valid_arxiv_ids}")

        # Kiểm tra semantic mismatch giữa claim và evidence
        claim_text = c.get("claim", "").lower()
        ev_text = c.get("evidence", "").lower()

        # Nếu claim nói về quantization nhưng cả evidence đoạn trích lẫn bài báo không hề có từ 'quantiz' hay 'bit'
        if "quantiz" in claim_text and ("quantiz" not in ev_text and "bit" not in ev_text):
            errors.append(f"CLAIM_{idx}_SEMANTIC_MISMATCH: Claim khẳng định về 'quantization' nhưng evidence chỉ nói về khái niệm khác (như distillation).")

    return errors


def _format_sources_for_critic(evidence: list[dict]) -> str:
    """Format danh sách evidence cho Critic LLM kiểm tra nội dung."""
    blocks = []
    for ev in evidence:
        aid = ev.get("arxiv_id", "")
        page = ev.get("page", 1)
        title = ev.get("title", "")
        text = ev.get("text", "").strip()
        blocks.append(f"[arXiv:{aid}, p. {page}] {title}\n{text}")
    return "\n\n".join(blocks)


def _parse_verdict_and_queries(raw_text: str) -> tuple[str, list[str]]:
    """Phân tích phán quyết PASS/FAIL từ LLM Critic."""
    verdict_match = re.search(r"VERDICT:\s*(PASS|FAIL)", raw_text, re.IGNORECASE)
    status = verdict_match.group(1).upper() if verdict_match else ("FAIL" if "FAIL" in raw_text[:100].upper() else "PASS")

    queries = []
    query_block = re.search(r"SUGGESTED_QUERIES:\s*(.*)", raw_text, re.DOTALL | re.IGNORECASE)
    if query_block:
        for line in query_block.group(1).strip().split("\n"):
            cleaned = line.strip().lstrip("123456789.- *")
            if cleaned and len(cleaned) > 5 and not cleaned.startswith("#"):
                queries.append(cleaned)

    return status, queries[:2]


def critic_node(state: ResearchState) -> dict:
    """Agent thẩm định kết hợp: Deterministic Code Validator + LLM Critic."""
    question = state.get("question", "")
    papers = state.get("papers", [])
    evidence = state.get("evidence", [])
    analysis = state.get("analysis", "")
    claims = state.get("claims", [])

    # BƯỚC 1: KIỂM SOÁT TẤT ĐỊNH BẰNG CODE (DETERMINISTIC VALIDATOR)
    code_errors = validate_analysis_deterministically(analysis, claims, papers, evidence)
    if code_errors:
        print(f"\n[Critic] ❌ Deterministic Validator FAILED với {len(code_errors)} lỗi:")
        for err in code_errors:
            print(f"  - {err}")

        suggested = [f"{question} key evidence", f"{question} comparative analysis"]
        return {
            "critique": "DETERMINISTIC AUDIT FAILED:\n" + "\n".join(f"- {e}" for e in code_errors),
            "critic_status": "FAIL",
            "sub_questions": suggested,
        }

    # BƯỚC 2: KIỂM ĐỊNH BẰNG LLM NẾU CODE VALIDATOR ĐÃ PASS
    prompt = CRITIC_PROMPT_TEMPLATE.format(
        question=question,
        evidence=_format_sources_for_critic(evidence),
        analysis=analysis,
    )

    llm = get_local_model(temperature=0.0)
    response = llm.invoke(prompt)
    critique = response.content.strip()

    status, suggested_queries = _parse_verdict_and_queries(critique)
    print(f"\n[Critic] Audit Completed -> VERDICT: [{status}]")

    result = {
        "critique": critique,
        "critic_status": status,
    }
    if status == "FAIL" and suggested_queries:
        result["sub_questions"] = suggested_queries

    return result
