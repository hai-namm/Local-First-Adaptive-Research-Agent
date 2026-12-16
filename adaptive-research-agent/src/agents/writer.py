from pathlib import Path
import re

from src.agents.analyzer import deduplicate_claims
from src.graph.state import ResearchState
from src.models.registry import extract_text_content, extract_token_usage, get_chat_model
from src.validation.report_verifier import (
    build_deterministic_evidence_gaps,
    build_deterministic_key_claims_section,
    format_claims_for_writer_prompt,
    verify_report_sentences,
)

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "writer.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    WRITER_PROMPT_TEMPLATE = f.read()

GROUNDED_RATIO_THRESHOLD = 0.65


def _build_deterministic_references(papers: list[dict], cited_ids: set[str]) -> str:
    """Compile the References section deterministically from verified paper metadata."""
    if not papers:
        return "## References\n*(No references recorded)*"

    paper_map = {p.get("arxiv_id", ""): p for p in papers if p.get("arxiv_id")}

    lines = ["## References"]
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

    if not included_ids and papers:
        p = papers[0]
        aid = p.get("arxiv_id", "")
        authors_str = ", ".join(p.get("authors", [])[:3])
        pub = p.get("published", "")
        title = p.get("title", "")
        url = p.get("url", f"https://arxiv.org/abs/{aid}")
        lines.append(f"- **[arXiv:{aid}]** {authors_str} ({pub}). *{title}*. [arXiv Link]({url})")

    return "\n".join(lines)


def _fallback_grounded_prose(claims: list[dict], max_claims: int = 3) -> str:
    """Construct minimal grounded prose directly from verified claims when draft sentences fail checks."""
    parts = []
    for idx, c in enumerate(claims[:max_claims], 1):
        cid = c.get("id") or f"C{idx}"
        text = (c.get("claim") or "").strip().rstrip(".")
        if text:
            parts.append(f"{text} [{cid}].")
    return " ".join(parts)


def writer_node(state: ResearchState) -> dict:
    """
    Synthesize the final research report from deduplicated claims, enforce sentence-level
    grounding verification, and compile Key Verified Claims, Evidence Gaps, and References in code.
    """
    question = state.get("question", "")
    papers = state.get("papers", [])
    evidence = state.get("evidence", [])
    raw_claims = state.get("claims", [])
    analysis = state.get("analysis", "")
    tier = state.get("model_tier", "LOCAL")
    status = str(state.get("critic_status", "PASS")).upper()
    uncovered = state.get("uncovered_sub_questions", [])

    if status == "INFRA_ERROR":
        report = (
            f"# Research Report: {question}\n\n"
            "## Status: Grounding Infrastructure Error\n"
            "The system could not verify evidence coverage due to a local embedding or vector store error.\n"
            "No research conclusions are reported to avoid unverified assertions."
        )
        return {
            "report": report,
            "grounded_sentence_ratio": 1.0,
            "dropped_sentences_count": 0,
        }

    if status == "ABSTAIN":
        report = (
            f"# Research Report: {question}\n\n"
            "## Status: Insufficient Evidence (Abstention)\n"
            "The system could not find any retrieved arXiv paper matching the requested entity or title "
            "and abstains from fabricating claims or citing unrelated work."
        )
        return {
            "claims": [],
            "report": report,
            "grounded_sentence_ratio": 1.0,
            "dropped_sentences_count": 0,
        }

    claims = deduplicate_claims(raw_claims) if raw_claims else []

    # Abstain immediately when Critic flags missing distinctive entities (e.g. fabricated paper titles)
    hard_failures = state.get("critic_hard_failures", []) or []
    if status == "FAIL" and any("MISSING_KEY_TERMS" in str(h) for h in hard_failures):
        quoted_titles = re.findall(r"['\"]([^'\"]{4,})['\"]", question or "")
        hyphen_ids = re.findall(r"\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9]+\b", question or "")
        distinctive_targets = [t.strip() for t in (quoted_titles + hyphen_ids) if len(t.strip()) >= 4]
        if distinctive_targets:
            corpus_blob = " ".join(
                [p.get("title", "") + " " + p.get("abstract", "") for p in papers]
                + [ev.get("text", "") for ev in evidence]
            ).lower()
            if all(t.lower() not in corpus_blob for t in distinctive_targets):
                report = (
                    f"# Research Report: {question}\n\n"
                    f"## Status: Insufficient Evidence (Abstention)\n"
                    f"The system could not find any retrieved arXiv paper matching "
                    f"({', '.join(distinctive_targets[:2])}) and abstains from fabricating claims or citing unrelated work."
                )
                return {
                    "claims": [],
                    "report": report,
                    "grounded_sentence_ratio": 1.0,
                    "dropped_sentences_count": 0,
                }

    if not evidence or not claims or "INSUFFICIENT_EVIDENCE" in analysis:
        report = (
            f"# Research Report: {question}\n\n"
            "## Status: Insufficient Evidence (Abstention)\n"
            "The system could not find verified scientific evidence in the retrieved arXiv papers "
            "to answer this question reliably."
        )
        return {
            "report": report,
            "grounded_sentence_ratio": 1.0,
            "dropped_sentences_count": 0,
        }

    claims_block = format_claims_for_writer_prompt(claims)
    llm = get_chat_model(tier=tier, temperature=0.1)

    total_in_tok = 0
    total_out_tok = 0
    best_ver = None
    retry_feedback = ""

    for attempt in range(2):
        prompt = WRITER_PROMPT_TEMPLATE.format(
            question=question,
            claims_block=claims_block,
            retry_feedback=retry_feedback,
        )
        response = llm.invoke(prompt)
        raw_report = extract_text_content(response.content)
        in_tok, out_tok = extract_token_usage(response)
        total_in_tok += in_tok
        total_out_tok += out_tok

        cleaned_draft = re.sub(r"\s*\[\s*(?:Synthesis|Inference)\s*\]", "", raw_report, flags=re.IGNORECASE)
        ver = verify_report_sentences(cleaned_draft, claims, evidence, question=question)

        if best_ver is None or (ver.grounded_sentence_ratio, ver.kept_sentences) > (
            best_ver.grounded_sentence_ratio,
            best_ver.kept_sentences,
        ):
            best_ver = ver

        if ver.grounded_sentence_ratio >= GROUNDED_RATIO_THRESHOLD and ver.kept_sentences > 0:
            break

        if attempt == 0:
            dropped_reasons = "; ".join(d.reason for d in ver.dropped[:4]) or "missing [C#] claim citations"
            retry_feedback = (
                "\nCRITICAL RETRY FEEDBACK:\n"
                f"Your previous draft had {len(ver.dropped)}/{ver.total_sentences} sentence(s) rejected "
                f"({dropped_reasons}). Rewrite concisely using ONLY facts explicitly present in [C1]..[C{len(claims)}]. "
                "Every single sentence MUST end with a valid [C#] tag and MUST NOT introduce any new technical terms or numbers.\n"
            )
            print(
                f"  [Writer ({tier})] Grounded ratio {ver.grounded_sentence_ratio:.2f} < {GROUNDED_RATIO_THRESHOLD} "
                f"({ver.kept_sentences}/{ver.total_sentences} kept) -> Regenerating once..."
            )

    assert best_ver is not None

    summary_text = best_ver.verified_summary or _fallback_grounded_prose(claims, max_claims=2)
    analysis_text = best_ver.verified_analysis or _fallback_grounded_prose(claims, max_claims=len(claims))

    key_claims_block = build_deterministic_key_claims_section(claims)
    gaps_block = build_deterministic_evidence_gaps(uncovered, best_ver.dropped)

    claim_sources_blob = " ".join(c.get("source", "") for c in claims)
    cited_ids = set(re.findall(r"(\d{4}\.\d{4,5})", summary_text + " " + analysis_text + " " + claim_sources_blob))
    references_block = _build_deterministic_references(papers, cited_ids)

    final_report = "\n\n".join([
        f"# {best_ver.title}",
        f"## Executive Summary\n{summary_text}",
        key_claims_block,
        f"## Detailed Comparative Analysis\n{analysis_text}",
        gaps_block,
        references_block,
    ])

    print(
        f"\n[Writer ({tier})] Produced report ({len(final_report)} chars) | "
        f"Grounded: {best_ver.kept_sentences}/{best_ver.total_sentences} ({best_ver.grounded_sentence_ratio:.0%}) | "
        f"Claims: {len(claims)} | Refs: {len(cited_ids)}"
    )
    return {
        "claims": claims,
        "report": final_report,
        "grounded_sentence_ratio": best_ver.grounded_sentence_ratio,
        "dropped_sentences_count": len(best_ver.dropped),
        "input_tokens": int(state.get("input_tokens", 0) or 0) + total_in_tok,
        "output_tokens": int(state.get("output_tokens", 0) or 0) + total_out_tok,
    }
