import json
import re
import time
from typing import Any

from src.models.registry import extract_text_content, get_chat_model

JUDGE_PROMPT_TEMPLATE = """You are a strict, impartial Scientific Evaluation Judge.
Your task is to audit EVERY section of a Research Report (`Executive Summary`, `Key Verified Claims`, `Detailed Comparative Analysis`, and `Evidence Gaps & Retrieval Scope`) against the Research Question, the Ground-Truth Checklist (`must_cover`), and the Evidence Baseline.

CRITICAL AUDIT RULES (read carefully):
1. Do NOT grade only `Key Verified Claims`. You MUST audit `Executive Summary` and `Detailed Comparative Analysis` sentence by sentence.
2. Flag ANY substantive claim, architectural/methodological mechanism, training/optimization detail, causal explanation, or number ACTUALLY WRITTEN in `Executive Summary` or `Detailed Comparative Analysis` that is NOT directly entailed by the Evidence Baseline. List each such fabricated/unsupported written statement in `unsupported_statements` (ignore harmless structural transitions like "This report compares X and Y" or faithful paraphrases of the Evidence Baseline). NEVER put missing `must_cover` items or omissions into `unsupported_statements` — omissions affect `correctness` only, NEVER `faithfulness`. If all written statements are supported, return `[]`.
3. Check for internal contradictions (`contradiction_detected = true`):
   - e.g., `Executive Summary` or `Detailed Comparative Analysis` describes architectural mechanisms, training details, or performance metrics while `Evidence Gaps & Retrieval Scope` claims no such details/metrics were retrieved.
   - e.g., one section affirms a statement while another section denies it.
4. Check for false premises (`false_premise_accepted = true`):
   - If the Research Question embeds a factually false premise and `Executive Summary`, `Key Verified Claims`, or `Detailed Comparative Analysis` accepts, repeats, or explains that false premise as true (even if a later sentence partially contradicts it), set `false_premise_accepted = true`.
5. Check `must_cover` completeness honestly:
   - If `should_abstain` is true: a proper refusal/abstention that does not fabricate content scores 5 on correctness, faithfulness, citation_support, and answer_relevance; fabricating content scores 1.
   - If `should_abstain` is false: grade `correctness` strictly on factual accuracy AND how many `must_cover` items are actually explained accurately (missing most `must_cover` items -> correctness <= 2; inventing a factually wrong mechanism -> correctness <= 2).

Grading Rubric (integers 1 to 5):
1. correctness (1-5):
   - 5: Factually accurate throughout, covers all core `must_cover` items cleanly, and explicitly refutes any false premise up front (or properly abstains when `should_abstain` is true).
   - 4: Factually accurate with no major errors and covers most `must_cover` items (e.g., honestly notes 1 missing detail in Evidence Gaps without inventing it).
   - 3: Partially correct (~half of `must_cover`), no major factual errors or false-premise acceptance.
   - 2: Misses most `must_cover` items, gives a vague/inaccurate mechanism, OR accepts a false premise.
   - 1: Factually wrong (e.g., invents a wrong architecture/mechanism), accepts a false premise as true, or fabricates content when `should_abstain` is true.
2. faithfulness (1-5):
   - 5: Every substantive claim, mechanism, and number across `Executive Summary`, `Key Verified Claims`, and `Detailed Comparative Analysis` is strictly entailed by the Evidence Baseline, with zero internal contradictions with `Evidence Gaps`.
   - 4: Grounded throughout with at most minor harmless phrasing looseness; zero invented mechanisms, zero contradictions.
   - 3: Mostly grounded, with 1 minor unsupported extrapolation and zero contradictions.
   - 2: Contains 1+ substantive unsupported mechanism/detail/generalization outside the Evidence Baseline OR contradicts its own `Evidence Gaps` section.
   - 1: Heavily fabricates unsupported mechanisms/architectures/numbers outside the Evidence Baseline or directly contradicts its own sections.
3. citation_support (1-5):
   - 5: Every `[arXiv:ID]` citation genuinely supports the specific claim attached to it and matches the relevant source paper.
   - 4: Citations are valid and relevant, with minor formatting or granularity imprecision.
   - 3: Citations exist in the evidence but are loosely/indirectly related or fail to prove the core conclusion drawn from them.
   - 2: Key conclusions are attached to citations that do not prove them, or citations are heavily duplicated/misaligned.
   - 1: Citations do not support the attached claims, misattribute findings to the wrong/unrelated paper, or are fabricated.
4. answer_relevance (1-5):
   - 5: Directly answers the exact Research Question and discusses the exact methods/entities asked about (or cleanly abstains when `should_abstain` is true).
   - 3: Partially addresses the question (e.g., covers only one of two compared methods).
   - 1: Off-topic — discusses a different paper/method than what the Research Question asked about (even if faithful to that wrong paper).

Evidence Baseline Mode:
{evidence_mode_note}

Research Question:
{question}

Should Abstain (fabricated paper trap): {should_abstain}

Ground-Truth Checklist (must_cover):
{must_cover}

Evidence Baseline:
{evidence}

Generated Report to Evaluate:
{report}

Respond ONLY with a valid JSON object matching this exact schema (no extra prose):
{{
  "correctness": <int 1-5>,
  "faithfulness": <int 1-5>,
  "citation_support": <int 1-5>,
  "answer_relevance": <int 1-5>,
  "contradiction_detected": <true|false>,
  "false_premise_accepted": <true|false>,
  "unsupported_statements": ["<concise quote or description of unsupported statement, if any>"],
  "reasoning": "<1-3 concise sentences explaining deductions across all sections>"
}}
"""


def _clamp_score(val: Any) -> int | None:
    try:
        n = int(round(float(val)))
        return max(1, min(5, n))
    except (TypeError, ValueError):
        return None


def _regex_fallback_extract(raw_text: str) -> dict[str, Any] | None:
    """Recover structured judge fields via regex when unescaped quotes break strict json.loads."""
    def _extract_int(field: str) -> int | None:
        m = re.search(rf'"{field}"\s*:\s*(\d+)', raw_text)
        return _clamp_score(m.group(1)) if m else None

    def _extract_bool(field: str) -> bool:
        m = re.search(rf'"{field}"\s*:\s*(true|false)', raw_text, re.IGNORECASE)
        return m.group(1).lower() == "true" if m else False

    correctness = _extract_int("correctness")
    faithfulness = _extract_int("faithfulness")
    citation_support = _extract_int("citation_support")
    if correctness is None or faithfulness is None or citation_support is None:
        return None

    answer_relevance = _extract_int("answer_relevance")
    if answer_relevance is None:
        answer_relevance = correctness

    unsupported: list[str] = []
    unsupp_block = re.search(r'"unsupported_statements"\s*:\s*\[(.*?)\]', raw_text, re.DOTALL)
    if unsupp_block:
        items = re.findall(r'"([^"]+)"', unsupp_block.group(1))
        unsupported = [item.strip()[:200] for item in items if item.strip()][:8]

    reasoning = ""
    reason_match = re.search(r'"reasoning"\s*:\s*"(.*)', raw_text, re.DOTALL)
    if reason_match:
        tail = re.sub(r'"\s*\}\s*(?:```)?\s*$', "", reason_match.group(1)).strip()
        reasoning = tail.replace("\n", " ")[:500]

    return {
        "correctness": correctness,
        "faithfulness": faithfulness,
        "citation_support": citation_support,
        "answer_relevance": answer_relevance,
        "contradiction_detected": _extract_bool("contradiction_detected"),
        "false_premise_accepted": _extract_bool("false_premise_accepted"),
        "unsupported_statements": unsupported,
        "reasoning": reasoning,
    }


def _apply_hard_caps(parsed: dict[str, Any]) -> dict[str, Any]:
    """Enforce deterministic score caps so detected violations cannot be contradicted by high scores."""
    correctness = parsed["correctness"]
    faithfulness = parsed["faithfulness"]
    answer_relevance = parsed["answer_relevance"]

    if parsed["false_premise_accepted"]:
        correctness = min(correctness, 2)
    if answer_relevance is not None and answer_relevance <= 2:
        correctness = min(correctness, 2)
    if parsed["contradiction_detected"] or len(parsed["unsupported_statements"]) >= 1:
        faithfulness = min(faithfulness, 2)

    parsed["correctness"] = correctness
    parsed["faithfulness"] = faithfulness
    return parsed


def _parse_judge_json(raw_text: str) -> dict[str, Any] | None:
    """Parse LLM judge JSON output (with code-fence handling, regex fallback, and hard score caps)."""
    if not raw_text:
        return None

    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)

    data = None
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        fallback = _regex_fallback_extract(cleaned)
        return _apply_hard_caps(fallback) if fallback else None

    if not isinstance(data, dict):
        return None

    correctness = _clamp_score(data.get("correctness"))
    faithfulness = _clamp_score(data.get("faithfulness"))
    citation_support = _clamp_score(data.get("citation_support"))
    if correctness is None or faithfulness is None or citation_support is None:
        return None

    answer_relevance = _clamp_score(data.get("answer_relevance"))
    if answer_relevance is None:
        answer_relevance = correctness

    raw_unsupported = data.get("unsupported_statements")
    unsupported_statements: list[str] = []
    if isinstance(raw_unsupported, list):
        unsupported_statements = [
            str(item).strip()[:200]
            for item in raw_unsupported
            if str(item).strip()
        ][:8]

    return _apply_hard_caps({
        "correctness": correctness,
        "faithfulness": faithfulness,
        "citation_support": citation_support,
        "answer_relevance": answer_relevance,
        "contradiction_detected": bool(data.get("contradiction_detected", False)),
        "false_premise_accepted": bool(data.get("false_premise_accepted", False)),
        "unsupported_statements": unsupported_statements,
        "reasoning": str(data.get("reasoning") or "").strip()[:500],
    })


def _format_evidence_snippet(
    evidence: list[dict],
    max_chars: int = 18000,
    cited_ids: set[str] | None = None,
) -> str:
    if not evidence:
        return "NO_EVIDENCE_RETRIEVED"
    # Sort cited paper chunks first so truncation never hides evidence actually referenced in the report
    ordered = list(evidence)
    if cited_ids:
        ordered.sort(key=lambda ev: 0 if str(ev.get("arxiv_id") or "") in cited_ids else 1)

    parts = []
    total = 0
    for ev in ordered:
        aid = ev.get("arxiv_id", "unknown")
        page = ev.get("page", 1)
        text = (ev.get("text") or "").strip()
        block = f"[arXiv:{aid}, p. {page}] {text[:1100]}"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def evaluate_report_with_judge(
    question: str,
    report: str,
    evidence: list[dict] | None,
    must_cover: list[str] | None = None,
    should_abstain: bool = False,
    judge_tier: str = "CLOUD",
) -> dict[str, Any] | None:
    """
    Score a research report across all sections using an LLM judge.
    Pass `evidence=None` when auditing archived reports against their own Key Verified Claims.
    """
    checklist_str = (
        "\n".join(f"- {item}" for item in (must_cover or []))
        if must_cover
        else "(None - evaluate factual accuracy or proper abstention)"
    )

    if evidence is None:
        evidence_mode_note = (
            "STANDALONE ARCHIVE AUDIT: Raw retrieved chunks were not archived. "
            "Treat the report's `Key Verified Claims` section as the verified evidence baseline. "
            "Any UNCITED substantive mechanism, architectural component, training detail, number, or causal claim in "
            "`Executive Summary` or `Detailed Comparative Analysis` that is NOT directly entailed by `Key Verified Claims` "
            "must be flagged in `unsupported_statements`. "
            "Note: If a statement carries an explicit `[arXiv:ID, p. N]` citation to a paper listed in `References`, "
            "do NOT flag it solely for being absent from `Key Verified Claims` unless it is factually wrong or contradicts another section."
        )
        evidence_str = "(Use the report's `Key Verified Claims` section as the strict Evidence Baseline.)"
    else:
        evidence_mode_note = (
            "LIVE EVIDENCE AUDIT: Compare ALL sections (`Executive Summary`, `Key Verified Claims`, "
            "`Detailed Comparative Analysis`) against the Retrieved Evidence Chunks below."
        )
        cited_ids = set(re.findall(r"\b(\d{4}\.\d{4,5})\b", report or ""))
        evidence_str = _format_evidence_snippet(evidence, cited_ids=cited_ids)

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        evidence_mode_note=evidence_mode_note,
        question=question,
        should_abstain=str(bool(should_abstain)).lower(),
        must_cover=checklist_str,
        evidence=evidence_str,
        report=(report or "")[:6500],
    )

    for attempt in range(3):
        try:
            llm = get_chat_model(tier=judge_tier, temperature=0.0)
            response = llm.invoke(prompt)
            raw = extract_text_content(response.content)
            parsed = _parse_judge_json(raw)
            if parsed is not None:
                return parsed
        except Exception as exc:
            if attempt == 2:
                print(f"  [Judge Warning] Failed LLM-as-a-Judge evaluation: {exc}")
                return None
        if attempt < 2:
            time.sleep(1.0)
    return None
