from pathlib import Path
import re

from src.graph.state import ResearchState
from src.models.registry import extract_text_content, extract_token_usage, get_chat_model

PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "analyzer.txt"
with open(PROMPT_PATH, "r", encoding="utf-8") as f:
    ANALYZER_PROMPT_TEMPLATE = f.read()

_DEDUP_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as", "that",
    "this", "these", "those", "it", "its", "and", "or", "but", "not", "can",
    "using", "used", "use", "via", "when", "while", "also", "such", "than",
}


def _format_evidence(evidence: list[dict], papers: list[dict] | None = None) -> str:
    """Format evidence chunks with canonical [arXiv:ID, p. X] headers and citation counts."""
    if not evidence:
        return "NO_EVIDENCE_AVAILABLE"

    cite_map = {
        str(p.get("arxiv_id") or ""): int(p.get("cited_by_count") or 0)
        for p in (papers or [])
        if p.get("arxiv_id")
    }

    blocks = []
    for ev in evidence:
        aid = ev.get("arxiv_id") or ev.get("paper_id") or "unknown"
        page = ev.get("page", 1)
        title = ev.get("title", "")
        text = ev.get("text", "").strip()
        cites = cite_map.get(str(aid), 0)
        cite_note = f" | Citations: {cites}" if cites > 0 else ""

        blocks.append(
            f"--- CHUNK [arXiv:{aid}, p. {page}]{cite_note} ---\n"
            f"Paper Title: {title}\n"
            f"Content: {text}"
        )
    return "\n\n".join(blocks)


def _normalize_source_citation(source: str) -> str:
    """Normalize source strings to canonical `[arXiv:XXXX.XXXXX, p. N]` tags."""
    if not source:
        return ""
    matches = re.findall(
        r"arXiv\s*:\s*(\d{4}\.\d{4,5})(?:v\d+)?(?:\s*\[[^\]]+\])?(?:[^,\]]*,\s*p\.?\s*(\d+))?",
        source,
        flags=re.IGNORECASE,
    )
    if not matches:
        return source.strip()
    formatted = []
    seen = set()
    for aid, page in matches:
        tag = f"[arXiv:{aid}, p. {page or '1'}]"
        if tag not in seen:
            seen.add(tag)
            formatted.append(tag)
    return " ".join(formatted)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())
    return {t for t in tokens if len(t) > 1 and t not in _DEDUP_STOPWORDS}


def _numeric_tokens(text: str) -> list[str]:
    """Count quantitative tokens while ignoring arXiv IDs."""
    cleaned = re.sub(r"\b\d{4}\.\d{4,5}(?:v\d+)?\b", "", text or "")
    return re.findall(r"\b\d+(?:[.,]\d+)?%?[x×]?\b", cleaned)


def _overlap_coefficient(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    denom = min(len(tokens_a), len(tokens_b))
    return (len(tokens_a & tokens_b) / denom) if denom > 0 else 0.0


def _claim_richness_key(claim_dict: dict) -> tuple[int, int, int]:
    """Prefer claims with more quantitative metrics when resolving duplicates."""
    claim_text = claim_dict.get("claim", "")
    ev_text = claim_dict.get("evidence", "")
    return (
        len(_numeric_tokens(claim_text)),
        len(_content_tokens(claim_text)),
        len(ev_text),
    )


_LEADING_BOILERPLATE_RE = re.compile(
    r"^(?:the\s+(?:paper|authors?|study)\s+(?:states?|mentions?|reports?|shows?|notes?|argues?|finds?|explains?)\s*(?:that\s*)?[:,]?\s*|"
    r"according\s+to\s+the\s+(?:paper|authors?)\s*[:,]?\s*|from\s*:\s*)",
    re.IGNORECASE,
)


def _clean_claim_text(text: str) -> str:
    """Strip leaked labels, boilerplate prefixes, empty parens, and unbalanced quotes."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    s = re.sub(r"\s*\*{0,2}EVIDENCE\*{0,2}\s*:\*{0,2}.*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\s*\(?\s*Paper\s+Title\s*:.*$", "", s, flags=re.IGNORECASE).strip()
    s = _LEADING_BOILERPLATE_RE.sub("", s).strip()
    s = re.sub(r"\(\s*\)", "", s).strip()
    s = s.strip(" *'")
    if s.startswith('"') and not s.endswith('"'):
        s = s.lstrip('"').strip()
    elif s.endswith('"') and s.count('"') % 2 == 1:
        s = s.rstrip('"').strip()
    elif s.startswith('"') and s.endswith('"') and len(s) >= 2:
        s = s[1:-1].strip()
    return re.sub(r"\s{2,}", " ", s).strip()


def _is_malformed_fragment(claim_text: str) -> bool:
    """Reject raw chunk dumps, mid-sentence lowercase fragments, or unbalanced quotes."""
    if not claim_text or len(claim_text) > 450:
        return True
    if claim_text.count('"') % 2 == 1:
        return True
    alpha = re.search(r"[A-Za-z]", claim_text)
    if alpha and alpha.group(0).islower():
        return True
    return False


def deduplicate_claims(claims: list[dict], overlap_threshold: float = 0.65) -> list[dict]:
    """
    Deduplicate extracted claims using normalized exact matching and Overlap Coefficient,
    keeping the most quantitatively informative claim on collision and assigning C1..Ck IDs.
    """
    kept: list[dict] = []
    kept_norm: list[str] = []
    kept_tokens: list[set[str]] = []

    for raw in claims:
        raw_claim = re.sub(r"\s+", " ", (raw.get("claim") or "").strip())
        if not raw_claim:
            continue
        if re.match(r"^(?:NOT\s+COVERED\s+IN\s+RETRIEVED\s+EVIDENCE|INSUFFICIENT_EVIDENCE)\b", raw_claim, re.IGNORECASE):
            continue
        claim_text = _clean_claim_text(raw_claim)
        if _is_malformed_fragment(claim_text):
            continue

        normalized_claim = re.sub(r"[^a-z0-9]+", " ", claim_text.lower()).strip()
        tokens = _content_tokens(claim_text)
        item = {
            "claim": claim_text,
            "evidence": re.sub(r"\s+", " ", (raw.get("evidence") or "").strip()),
            "source": _normalize_source_citation(raw.get("source", "")),
        }

        dup_idx: int | None = None
        for idx, existing_norm in enumerate(kept_norm):
            if normalized_claim == existing_norm:
                dup_idx = idx
                break
            if min(len(tokens), len(kept_tokens[idx])) >= 4:
                if _overlap_coefficient(tokens, kept_tokens[idx]) >= overlap_threshold:
                    dup_idx = idx
                    break

        if dup_idx is None:
            kept.append(item)
            kept_norm.append(normalized_claim)
            kept_tokens.append(tokens)
        elif _claim_richness_key(item) > _claim_richness_key(kept[dup_idx]):
            kept[dup_idx] = item
            kept_norm[dup_idx] = normalized_claim
            kept_tokens[dup_idx] = tokens

    for idx, c in enumerate(kept, 1):
        c["id"] = f"C{idx}"
    return kept


def _parse_claims(raw_text: str) -> list[dict]:
    """Parse structured CLAIM/EVIDENCE/SOURCE blocks with fallbacks for local model formatting."""
    claims = []
    if not raw_text:
        return claims

    cleaned = re.sub(r"\*{1,2}(CLAIM|EVIDENCE|SOURCE)\*{1,2}:?", r"\1:", raw_text, flags=re.IGNORECASE)

    pattern = re.compile(
        r"(?:^|\n)\s*(?:[-*]|\d+\.)?\s*CLAIM:\s*(?P<claim>.+?)"
        r"(?:\n\s*(?:[-*]|\d+\.)?\s*EVIDENCE:\s*(?P<evidence>.+?))?"
        r"\n\s*(?:[-*]|\d+\.)?\s*SOURCE:\s*(?P<source>.+?)"
        r"(?=\n\s*(?:[-*]|\d+\.)?\s*CLAIM:|\n\s*#{1,4}\s|\Z)",
        re.IGNORECASE | re.DOTALL,
    )

    for match in pattern.finditer(cleaned):
        claim_val = match.group("claim").strip(" *\"'")
        ev_val = (match.group("evidence") or "").strip(" *\"'")
        src_val = match.group("source").strip(" *\"'")
        if claim_val and src_val:
            claims.append({
                "claim": claim_val,
                "evidence": ev_val,
                "source": src_val,
            })

    if not claims:
        lines = cleaned.split("\n")
        current_claim = ""
        current_evidence = ""
        for line in lines:
            line_str = line.strip()
            if re.match(r"^(?:[-*]|\d+\.)?\s*CLAIM:", line_str, re.IGNORECASE):
                current_claim = re.sub(r"^(?:[-*]|\d+\.)?\s*CLAIM:\s*", "", line_str, flags=re.IGNORECASE).strip()
            elif re.match(r"^(?:[-*]|\d+\.)?\s*EVIDENCE:", line_str, re.IGNORECASE):
                current_evidence = re.sub(r"^(?:[-*]|\d+\.)?\s*EVIDENCE:\s*", "", line_str, flags=re.IGNORECASE).strip()
            elif re.match(r"^(?:[-*]|\d+\.)?\s*SOURCE:", line_str, re.IGNORECASE) or "[arXiv:" in line_str:
                if current_claim:
                    claims.append({
                        "claim": current_claim,
                        "evidence": current_evidence,
                        "source": line_str,
                    })
                    current_claim = ""
                    current_evidence = ""

    if not claims:
        cite_re = re.compile(
            r"[\[\(]?\s*arXiv\s*:\s*(\d{4}\.\d{4,5})(?:\s*,\s*p\.?\s*(\d+))?\s*[\]\)]?",
            re.IGNORECASE,
        )
        for line in cleaned.split("\n"):
            line_str = line.strip()
            if not line_str or line_str.startswith("#"):
                continue
            citation = cite_re.search(line_str)
            if not citation:
                continue
            aid = citation.group(1)
            page = citation.group(2) or "1"
            source = f"[arXiv:{aid}, p. {page}]"
            claim_text = re.sub(r"^(?:[-*]|\d+\.)\s*", "", line_str)
            claim_text = re.sub(
                r"^(?:CLAIM|EVIDENCE|SOURCE)\s*:\s*", "", claim_text, flags=re.IGNORECASE
            )
            claim_text = cite_re.sub("", claim_text).strip(" *\"'.,;:-")
            claim_text = re.sub(r"\s{2,}", " ", claim_text)
            if len(claim_text) >= 20:
                claims.append({
                    "claim": claim_text,
                    "evidence": claim_text,
                    "source": source,
                })

    return deduplicate_claims(claims)


def analyzer_node(state: ResearchState) -> dict:
    """Extract verified, deduplicated claims strictly grounded in retrieved evidence."""
    question = state.get("question", "")
    papers = state.get("papers", [])
    evidence = state.get("evidence", [])
    tier = state.get("model_tier", "LOCAL")

    if not evidence:
        print(f"[Analyzer ({tier})] No evidence available. Skipping analysis.")
        return {
            "analysis": "INSUFFICIENT_EVIDENCE: No relevant retrieved papers available.",
            "claims": [],
        }

    formatted_evidence = _format_evidence(evidence, papers=papers)
    prompt = ANALYZER_PROMPT_TEMPLATE.format(
        question=question,
        evidence=formatted_evidence,
    )

    llm = get_chat_model(tier=tier, temperature=0.1)
    response = llm.invoke(prompt)
    analysis = extract_text_content(response.content)
    in_tok, out_tok = extract_token_usage(response)

    claims = _parse_claims(analysis)
    print(f"\n[Analyzer ({tier})] Produced analysis ({len(analysis)} chars) with {len(claims)} verified claims.")
    for idx, c in enumerate(claims, 1):
        print(f"  Claim {idx}: {c['claim'][:60]}... (Source: {c['source']})")

    return {
        "analysis": analysis,
        "claims": claims,
        "input_tokens": int(state.get("input_tokens", 0) or 0) + in_tok,
        "output_tokens": int(state.get("output_tokens", 0) or 0) + out_tok,
    }
