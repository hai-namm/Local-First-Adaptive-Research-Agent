from pathlib import Path
import re

from src.graph.state import ResearchState
from src.models.registry import extract_text_content, extract_token_usage, get_chat_model
from src.research.entity_extractor import extract_technical_entities
from src.validation.grounding import validate_grounding

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "critic.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    CRITIC_PROMPT_TEMPLATE = f.read()

_ABSOLUTIST_QUALIFIERS = {
    "permanently", "always", "never", "exclusively",
    "solely", "entirely", "completely", "overwrites", "destroys",
}
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|rather\s+than|instead\s+of|contrary\s+to|does\s+not|do\s+not|cannot)\b",
    re.IGNORECASE,
)


def _qualifier_stem(word: str) -> str:
    if word.endswith("ly") and len(word) > 5:
        return word[:-2]
    if word.endswith("s") and len(word) > 5:
        return word[:-1]
    return word


def validate_analysis_deterministically(
    analysis: str,
    claims: list[dict],
    papers: list[dict],
    evidence: list[dict],
    key_terms: list[str] | None = None,
) -> list[str]:
    """Run deterministic checks on extracted claims prior to LLM peer review."""
    errors = []

    if not evidence or "INSUFFICIENT_EVIDENCE" in analysis:
        errors.append("NO_EVIDENCE: No retrieved evidence available for verification.")
        return errors

    if not claims:
        errors.append("NO_CLAIMS: No structured claims were extracted from the analysis.")
        return errors

    valid_arxiv_ids = {p.get("arxiv_id") for p in papers if p.get("arxiv_id")}
    cited_ids = set(re.findall(r"(\d{4}\.\d{4,5})", analysis))

    hallucinated_ids = cited_ids - valid_arxiv_ids
    if hallucinated_ids:
        errors.append(f"HALLUCINATED_ARXIV_IDS: Cited IDs absent from retrieved papers: {hallucinated_ids}")

    if re.search(r"\[\s*(?:Synthesis|Inference)\s*\]", analysis, re.IGNORECASE):
        errors.append("INVALID_SYNTHESIS_TAG: Synthetic citation tag used instead of [arXiv:ID].")

    distinct_token_sets: list[set[str]] = []
    for c in claims:
        toks = set(re.findall(r"[a-z0-9]{3,}", (c.get("claim") or "").lower()))
        if not toks:
            continue
        is_dup = False
        for prev in distinct_token_sets:
            union = len(toks | prev)
            if union > 0 and (len(toks & prev) / union) >= 0.78:
                is_dup = True
                break
        if not is_dup:
            distinct_token_sets.append(toks)

    if len(claims) >= 2 and len(distinct_token_sets) <= 1:
        errors.append(
            f"LOW_CLAIM_DIVERSITY: All {len(claims)} claims are near-duplicates ({len(distinct_token_sets)} distinct)."
        )

    all_evidence_text = " ".join([e.get("text", "") for e in evidence]).lower()

    for idx, c in enumerate(claims, 1):
        src = c.get("source", "")
        c_ids = set(re.findall(r"(\d{4}\.\d{4,5})", src))
        if not c_ids:
            errors.append(f"CLAIM_{idx}_MISSING_SOURCE: Claim '{c.get('claim', '')[:40]}' is missing [arXiv:..., p. ...].")
        elif not c_ids.issubset(valid_arxiv_ids):
            errors.append(f"CLAIM_{idx}_INVALID_SOURCE: Claim cites unretrieved paper IDs: {c_ids - valid_arxiv_ids}")

        claim_text = c.get("claim", "")
        claim_entities = extract_technical_entities(claim_text)
        ev_text = c.get("evidence", "").lower()

        # Reject verbatim chunk dumps, mid-sentence fragments, and boilerplate prefixes
        first_alpha = re.search(r"[A-Za-z]", claim_text)
        if (
            len(claim_text) > 450
            or claim_text.count('"') % 2 == 1
            or (first_alpha and first_alpha.group(0).islower())
            or re.match(r"^\s*(?:the\s+paper\s+(?:states?|mentions?|reports?)|the\s+authors?\s+state)\b", claim_text, re.IGNORECASE)
        ):
            errors.append(
                f"CLAIM_{idx}_MALFORMED_FRAGMENT: Claim '{claim_text[:45]}' is an unparaphrased or malformed fragment."
            )

        # Catch ungrounded absolutist qualifiers asserted affirmatively (e.g. false-premise repetition)
        if not _NEGATION_RE.search(claim_text):
            claim_words = re.findall(r"[a-z]+", claim_text.lower())
            for word in claim_words:
                if word in _ABSOLUTIST_QUALIFIERS:
                    stem = _qualifier_stem(word)
                    if word not in all_evidence_text and stem not in all_evidence_text:
                        errors.append(
                            f"CLAIM_{idx}_UNSUPPORTED_QUALIFIER: Claim asserts unsupported qualifier '{word}' absent from retrieved evidence."
                        )
                        break

        ungrounded_entities = []
        for entity in claim_entities:
            stem = entity[:5] if len(entity) >= 6 else entity
            if stem not in ev_text and stem not in all_evidence_text:
                ungrounded_entities.append(entity)

        if len(claim_entities) >= 2 and len(ungrounded_entities) >= 2 and len(ungrounded_entities) > len(claim_entities) * 0.5:
            errors.append(
                f"CLAIM_{idx}_UNGROUNDED_ENTITIES: Claim references entities {ungrounded_entities} not found in evidence."
            )

    # Check comparative/multi-entity coverage: terms present in evidence must not be dropped from claims
    if key_terms:
        ev_distinctive = [
            t.strip() for t in key_terms
            if len(t.strip()) >= 3 and t.strip().lower() in all_evidence_text
        ]
        if len(ev_distinctive) >= 2:
            claims_blob = " ".join((c.get("claim") or "") for c in claims).lower()
            for term in ev_distinctive:
                t_low = term.lower()
                stem = t_low[:5] if len(t_low) >= 6 else t_low
                if t_low not in claims_blob and stem not in claims_blob:
                    errors.append(
                        f"MISSING_ENTITY_IN_CLAIMS: Core question term '{term}' is present in evidence but absent from extracted claims."
                    )

    return errors


def _format_sources_for_critic(evidence: list[dict]) -> str:
    blocks = []
    for ev in evidence:
        aid = ev.get("arxiv_id", "")
        page = ev.get("page", 1)
        title = ev.get("title", "")
        text = ev.get("text", "").strip()
        blocks.append(f"[arXiv:{aid}, p. {page}] {title}\n{text}")
    return "\n\n".join(blocks)


def _parse_verdict_and_queries(raw_text: str) -> tuple[str, list[str]]:
    """Parse PASS / PARTIAL_PASS / FAIL verdict and follow-up search queries from Critic output."""
    verdict_match = re.search(
        r"VERDICT:\s*(PARTIAL_PASS|PASS|FAIL)", raw_text, re.IGNORECASE
    )
    if verdict_match:
        status = verdict_match.group(1).upper()
    else:
        head = raw_text[:200].upper()
        if "PARTIAL_PASS" in head:
            status = "PARTIAL_PASS"
        elif "FAIL" in head:
            status = "FAIL"
        else:
            status = "PASS"

    queries = []
    query_block = re.search(r"SUGGESTED_QUERIES:\s*(.*)", raw_text, re.DOTALL | re.IGNORECASE)
    if query_block:
        for line in query_block.group(1).strip().split("\n"):
            cleaned = line.strip().lstrip("123456789.- *")
            if cleaned and len(cleaned) > 5 and not cleaned.startswith("#"):
                queries.append(cleaned)

    return status, queries[:2]


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result


def _fail_result(
    hard_failures: list[str],
    grounding,
    sub_questions: list[str],
    question: str,
) -> dict:
    suggested: list[str] = []
    if grounding.missing_terms:
        suggested.extend(f'"{t}"' for t in grounding.missing_terms[:2])
    if grounding.uncovered_subqs:
        suggested.extend(grounding.uncovered_subqs)
    if not suggested:
        suggested = sub_questions or [question]
    suggested = _dedupe(suggested)[:2]

    print(f"[Critic] HARD FAIL ({len(hard_failures)} issues):")
    for err in hard_failures:
        print(f"  - {err}")

    return {
        "critique": "DETERMINISTIC & GROUNDING AUDIT FAILED:\n"
        + "\n".join(f"- {e}" for e in hard_failures),
        "critic_status": "FAIL",
        "critic_hard_failures": hard_failures,
        "uncovered_sub_questions": list(grounding.uncovered_subqs),
        "grounding_coverage": grounding.coverage,
        "sub_questions": suggested,
    }


def critic_node(state: ResearchState) -> dict:
    """
    Evaluate extracted claims using deterministic checks, semantic grounding coverage,
    and an LLM peer-review audit routed to the active tier.
    """
    question = state.get("question", "")
    key_terms = state.get("key_terms", [])
    sub_questions = state.get("sub_questions", [])
    papers = state.get("papers", [])
    evidence = state.get("evidence", [])
    analysis = state.get("analysis", "")
    claims = state.get("claims", [])
    tier = state.get("model_tier", "LOCAL")

    code_errors = validate_analysis_deterministically(
        analysis, claims, papers, evidence, key_terms=key_terms
    )
    grounding = validate_grounding(key_terms, sub_questions, claims, evidence)
    hard_failures = _dedupe(code_errors + grounding.hard_issues)

    if hard_failures:
        return _fail_result(hard_failures, grounding, sub_questions, question)

    if grounding.status == "INFRA_ERROR":
        print("[Critic] INFRA_ERROR: Grounding validator failed.")
        return {
            "critique": "GROUNDING INFRASTRUCTURE ERROR:\n"
            + "\n".join(f"- {e}" for e in grounding.issues),
            "critic_status": "INFRA_ERROR",
            "critic_hard_failures": [],
            "uncovered_sub_questions": list(grounding.uncovered_subqs),
            "grounding_coverage": grounding.coverage,
        }

    # Secondary coverage gaps proceed straight to the Writer with explicit Evidence Gaps.
    if grounding.status == "PARTIAL_PASS":
        gaps = list(grounding.uncovered_subqs)
        print(
            f"[Critic] PARTIAL_PASS | coverage={grounding.coverage:.0%} "
            f"| remaining gaps={len(gaps)}"
        )
        return {
            "critique": (
                f"PARTIAL_PASS: {grounding.coverage:.0%} sub-questions covered. "
                f"Missing: {gaps[:3]}"
            ),
            "critic_status": "PARTIAL_PASS",
            "critic_hard_failures": [],
            "uncovered_sub_questions": gaps,
            "grounding_coverage": grounding.coverage,
        }

    prompt = CRITIC_PROMPT_TEMPLATE.format(
        question=question,
        evidence=_format_sources_for_critic(evidence),
        analysis=analysis,
    )

    llm = get_chat_model(tier=tier, temperature=0.0)
    response = llm.invoke(prompt)
    critique = extract_text_content(response.content)
    in_tok, out_tok = extract_token_usage(response)

    status, suggested_queries = _parse_verdict_and_queries(critique)
    print(f"\n[Critic ({tier})] LLM Audit Completed -> VERDICT: [{status}]")

    result = {
        "critique": critique,
        "critic_status": status,
        "critic_hard_failures": [] if status != "FAIL" else [critique],
        "uncovered_sub_questions": list(grounding.uncovered_subqs),
        "grounding_coverage": grounding.coverage,
        "input_tokens": int(state.get("input_tokens", 0) or 0) + in_tok,
        "output_tokens": int(state.get("output_tokens", 0) or 0) + out_tok,
    }
    if status == "FAIL" and suggested_queries:
        result["sub_questions"] = suggested_queries

    return result
