from pathlib import Path
import re

from src.graph.state import ResearchState
from src.models.registry import extract_text_content, get_chat_model

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "analyzer.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    ANALYZER_PROMPT_TEMPLATE = f.read()


def _format_evidence(evidence: list[dict]) -> str:
    """Format danh sách evidence sử dụng arxiv_id chuẩn làm citation key."""
    if not evidence:
        return "NO_EVIDENCE_AVAILABLE"

    blocks = []
    for ev in evidence:
        aid = ev.get("arxiv_id") or ev.get("paper_id") or "unknown"
        page = ev.get("page", 1)
        title = ev.get("title", "")
        text = ev.get("text", "").strip()

        blocks.append(
            f"--- CHUNK [arXiv:{aid}, p. {page}] ---\n"
            f"Paper Title: {title}\n"
            f"Content: {text}"
        )
    return "\n\n".join(blocks)


def _parse_claims(raw_text: str) -> list[dict]:
    """Parse các claim có cấu trúc từ phản hồi của LLM."""
    claims = []
    # Pattern bắt CLAIM, EVIDENCE, SOURCE
    pattern = re.compile(
        r"CLAIM:\s*(?P<claim>[^\n]+)\s*\n\s*EVIDENCE:\s*(?P<evidence>[^\n]+)\s*\n\s*SOURCE:\s*(?P<source>[^\n]+)",
        re.IGNORECASE,
    )
    for match in pattern.finditer(raw_text):
        claims.append({
            "claim": match.group("claim").strip(),
            "evidence": match.group("evidence").strip(),
            "source": match.group("source").strip(),
        })
    return claims


def analyzer_node(state: ResearchState) -> dict:
    """Agent trích xuất Claims có kiểm chứng dựa trên bằng chứng thực tế."""
    question = state.get("question", "")
    evidence = state.get("evidence", [])
    tier = state.get("model_tier", "LOCAL")

    # CHẶN ĐỨNG: Nếu không có evidence, không gọi LLM để tránh bịa chuyện
    if not evidence:
        print(f"\n[Analyzer ({tier})] ⚠️ Không có evidence nào được tìm thấy. Bỏ qua phân tích.")
        return {
            "analysis": "INSUFFICIENT_EVIDENCE: Không tìm thấy bất kỳ tài liệu nào phù hợp trên arXiv.",
            "claims": [],
        }

    formatted_evidence = _format_evidence(evidence)

    prompt = ANALYZER_PROMPT_TEMPLATE.format(
        question=question,
        evidence=formatted_evidence,
    )

    llm = get_chat_model(tier=tier, temperature=0.1)
    response = llm.invoke(prompt)
    analysis = extract_text_content(response.content)

    claims = _parse_claims(analysis)
    print(f"\n[Analyzer ({tier})] Produced analysis ({len(analysis)} chars) with {len(claims)} verified claims.")
    for idx, c in enumerate(claims, 1):
        print(f"  Claim {idx}: {c['claim'][:60]}... (Source: {c['source']})")

    return {
        "analysis": analysis,
        "claims": claims,
    }


if __name__ == "__main__":
    test_state: ResearchState = {
        "question": "Compare LoRA and QLoRA fine-tuning",
        "model_tier": "LOCAL",
        "evidence": [
            {
                "arxiv_id": "2305.14314",
                "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
                "page": 2,
                "text": "QLoRA reduces the memory footprint of fine-tuning large language models to a single 48GB GPU.",
            }
        ],
    }
    result = analyzer_node(test_state)
    print("Claims parsed:", result["claims"])
