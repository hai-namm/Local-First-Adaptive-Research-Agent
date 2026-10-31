from pathlib import Path
import re

from src.graph.state import ResearchState
from src.models.registry import extract_text_content, get_chat_model

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "writer.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    WRITER_PROMPT_TEMPLATE = f.read()


def _build_deterministic_references(papers: list[dict], cited_ids: set[str]) -> str:
    """
    Tự động sinh mục References hoàn toàn bằng code từ metadata của papers:
    - Chỉ đưa vào những paper thực sự tồn tại trong danh sách đã tải.
    - Ưu tiên những paper có xuất hiện trong trích dẫn của bài viết.
    """
    if not papers:
        return "## References\n*(Không có tài liệu tham khảo nào được ghi nhận)*"

    paper_map = {p.get("arxiv_id", ""): p for p in papers if p.get("arxiv_id")}

    lines = ["## References"]
    # 1. Đưa các paper được trích dẫn lên đầu
    included_ids = set()
    for aid in sorted(cited_ids):
        if aid in paper_map:
            p = paper_map[aid]
            authors_str = ", ".join(p.get("authors", [])[:3])
            if len(p.get("authors", [])) > 3:
                authors_str += " et al."
            pub = p.get("published", "")
            title = p.get("title", "")
            url = p.get("url", f"https://arxiv.org/abs/{aid}")
            lines.append(f"- **[arXiv:{aid}]** {authors_str} ({pub}). *{title}*. [arXiv Link]({url})")
            included_ids.add(aid)

    # 2. Bổ sung các paper còn lại trong phiên nếu chưa được cite trực tiếp
    for p in papers:
        aid = p.get("arxiv_id", "")
        if aid and aid not in included_ids:
            authors_str = ", ".join(p.get("authors", [])[:3])
            if len(p.get("authors", [])) > 3:
                authors_str += " et al."
            pub = p.get("published", "")
            title = p.get("title", "")
            url = p.get("url", f"https://arxiv.org/abs/{aid}")
            lines.append(f"- **[arXiv:{aid}]** {authors_str} ({pub}). *{title}*. [arXiv Link]({url})")

    return "\n".join(lines)


def writer_node(state: ResearchState) -> dict:
    """Agent soạn thảo báo cáo hoàn chỉnh, kết hợp References tất định bằng Code."""
    question = state.get("question", "")
    papers = state.get("papers", [])
    evidence = state.get("evidence", [])
    analysis = state.get("analysis", "")
    tier = state.get("model_tier", "LOCAL")

    # CHẶN ĐỨNG: Nếu không có bằng chứng, trả báo cáo cảnh báo và kết thúc
    if not evidence or "INSUFFICIENT_EVIDENCE" in analysis:
        report = (
            f"# Báo Cáo Nghiên Cứu: {question}\n\n"
            f"## Trạng Thái: Thiếu Bằng Chứng Xác Thực\n"
            f"Hệ thống không tìm thấy đủ tài liệu khoa học liên quan trên arXiv để đưa ra câu trả lời có kiểm chứng.\n"
            f"Vui lòng thử lại với câu hỏi cụ thể hơn hoặc mở rộng phạm vi tìm kiếm."
        )
        return {"report": report}

    prompt = WRITER_PROMPT_TEMPLATE.format(
        question=question,
        analysis=analysis,
    )

    llm = get_chat_model(tier=tier, temperature=0.2)
    response = llm.invoke(prompt)
    raw_report = extract_text_content(response.content)

    # Cắt bỏ phần References mà LLM có thể tự ý viết thêm
    clean_report = re.split(r"\n#{1,3}\s*References", raw_report, flags=re.IGNORECASE)[0].strip()

    # Tìm tất cả arXiv ID được trích dẫn trong văn bản
    cited_ids = set(re.findall(r"(\d{4}\.\d{4,5})", clean_report + analysis))

    # Sinh mục References chính xác 100% bằng code từ metadata thực tế
    references_block = _build_deterministic_references(papers, cited_ids)

    final_report = f"{clean_report}\n\n{references_block}"

    print(f"\n[Writer ({tier})] Produced verified report ({len(final_report)} chars) with {len(papers)} real references.")
    return {"report": final_report}
