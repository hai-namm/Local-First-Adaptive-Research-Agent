"""
Sentence-level post-synthesis report verifier.

Audits both `Executive Summary` and `Detailed Comparative Analysis` sentence by sentence:
1. Claim-ID Binding: factual statements require at least one valid [C#] citation (gap/abstention statements exempted).
2. Numeric Grounding: numeric values must appear in the cited claims/chunks or original question.
3. Technical Entity Grounding: proper nouns, acronyms, and technical hyphenated compounds must be grounded in cited evidence.
"""

from dataclasses import dataclass, field
import re

_NEGATIVE_GAP_RE = re.compile(
    r"\b(?:does\s+not\s+(?:contain|cover|mention|provide|include|discuss|specify)|"
    r"do\s+not\s+(?:contain|cover|mention|provide|include|discuss|specify)|"
    r"not\s+(?:covered|mentioned|provided|included|present|found)\s+in|"
    r"absent\s+from|no\s+(?:verified\s+)?evidence\b|insufficient\s+evidence|"
    r"could\s+not\s+find|none\s+of\s+the\s+(?:retrieved\s+)?(?:chunks|papers))\b",
    re.IGNORECASE,
)

_COMMON_HYPHEN_MODIFIERS = {
    "well-known", "well-suited", "well-established", "state-of-the-art",
    "long-term", "short-term", "real-world", "high-level", "low-level",
    "end-to-end", "so-called", "built-in", "up-to-date", "trade-off",
    "trade-offs", "large-scale", "small-scale", "full-scale", "fine-tune",
    "fine-tuned", "fine-tuning", "pre-trained", "pre-training", "out-of-the-box",
    "non-trivial", "co-designed", "general-purpose", "multi-step", "single-step",
    "cost-effective", "time-consuming", "resource-constrained", "consumer-grade",
    "high-precision", "low-precision", "near-parity", "layer-wise", "element-wise",
    "coordinate-wise", "token-wise", "channel-wise", "block-wise", "step-by-step",
}

_BENIGN_PROPER_WORDS = {
    "The", "This", "That", "These", "Those", "However", "Furthermore",
    "Additionally", "Moreover", "Specifically", "Notably", "In", "By", "For",
    "While", "Whereas", "Although", "Because", "Since", "When", "During",
    "Unlike", "Both", "Each", "All", "Some", "Many", "Most", "Overall",
    "Finally", "First", "Second", "Third", "Instead", "Rather", "Contrary",
    "Based", "According", "Consequently", "Therefore", "Thus", "Despite",
    "Figure", "Table", "Section", "Equation", "Theorem", "Algorithm", "Appendix",
    "Executive", "Summary", "Detailed", "Comparative", "Analysis", "Evidence",
    "References", "Method", "Approach", "Model", "Models", "Paper", "Study",
    "Research", "Training", "Inference", "Deployment", "Evaluation", "Results",
    "Performance", "Architecture", "Optimization", "Quantization", "Adaptation",
    "Attention", "Transformer", "Transformers", "Experts", "Routing", "Memory",
    "Matrix", "Matrices", "Weights", "Parameters", "Gradients", "Layers",
    "Tokens", "Sequences", "Dataset", "Datasets", "Benchmark", "Benchmarks",
    "Single", "Double", "Standard", "Pretrained", "Frozen", "Sparse", "Dense",
    "Global", "Local", "Linear", "Quadratic", "Exact", "Fast", "Efficient",
    "Compact", "Low", "High", "Large", "Small", "Full", "Key", "Core",
    "Abstract", "Introduction", "Conclusion", "Discussion", "Limitations",
}


@dataclass
class DroppedSentence:
    section: str
    sentence: str
    reason: str
    ungrounded_terms: list[str] = field(default_factory=list)


@dataclass
class ReportVerificationResult:
    title: str
    verified_summary: str
    verified_analysis: str
    total_sentences: int
    kept_sentences: int
    grounded_sentence_ratio: float
    dropped: list[DroppedSentence] = field(default_factory=list)


def _light_stem(token: str) -> str:
    t = token.lower()
    if len(t) <= 4:
        return t
    if t.endswith("ies") and len(t) > 5:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        base = t[:-3]
        return base[:-1] if len(base) > 3 and base[-1] == base[-2] else base
    if t.endswith("ed") and len(t) > 4:
        base = t[:-2]
        return base[:-1] if len(base) > 3 and base[-1] == base[-2] else base
    if t.endswith("es") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 4:
        return t[:-1]
    return t


def _extract_stemmed_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"\[C\d+(?:\s*[,;]\s*C\d+)*\]", " ", text or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"\[arXiv:[^\]]+\]", " ", cleaned, flags=re.IGNORECASE)
    raw_tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{1,}", cleaned)
    stems: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        stems.add(low)
        stems.add(_light_stem(low))
        if "-" in low:
            for part in low.split("-"):
                if len(part) >= 2:
                    stems.add(part)
                    stems.add(_light_stem(part))
    return stems


def _extract_numbers(text: str) -> set[str]:
    """Extract numeric tokens while ignoring arXiv IDs, page numbers, and [C#] tags."""
    if not text:
        return set()
    cleaned = re.sub(r"\[C\d+(?:\s*[,;]\s*C\d+)*\]", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[?arXiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?(?:[^\]]*)\]?", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bp\.\s*\d+\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d{4}\.\d{4,5}\b", " ", cleaned)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", cleaned)
    attached = re.findall(r"(?<![a-zA-Z0-9])\d+(?:\.\d+)?(?=[a-zA-Z%×x-])", cleaned)
    return set(nums) | set(attached)


def _extract_claim_ids(sentence: str) -> list[str]:
    ids: list[str] = []
    for block in re.findall(r"\[([^\]]+)\]", sentence or ""):
        for cid in re.findall(r"\bC(\d+)\b", block, flags=re.IGNORECASE):
            tag = f"C{cid}"
            if tag not in ids:
                ids.append(tag)
    return ids


def _extract_technical_entities(sentence: str) -> list[str]:
    """
    Extract technical entities (hyphenated compounds, acronyms, mixed-case terms,
    and mid-sentence proper nouns) without flagging ordinary prose words.
    """
    cleaned = re.sub(r"\[C\d+(?:\s*[,;]\s*C\d+)*\]", " ", sentence or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"\[arXiv:[^\]]+\]", " ", cleaned, flags=re.IGNORECASE)

    entities: list[str] = []
    seen_low: set[str] = set()

    def _add(tok: str) -> None:
        low = tok.lower()
        if low not in seen_low:
            seen_low.add(low)
            entities.append(tok)

    for m in re.finditer(r"\b[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+\b", cleaned):
        tok = m.group(0)
        low = tok.lower()
        if low in _COMMON_HYPHEN_MODIFIERS or re.fullmatch(r"\d+(?:-\d+)+", tok):
            continue
        _add(tok)

    for m in re.finditer(r"\b(?:[A-Z]{2,}[a-z0-9]*|[A-Z][a-z]+[A-Z][a-zA-Z0-9]*|[a-z]+[A-Z][a-zA-Z0-9]*)\b", cleaned):
        tok = m.group(0)
        if tok in _BENIGN_PROPER_WORDS or tok in {"II", "III", "IV", "VI"}:
            continue
        _add(tok)

    words_with_pos = list(re.finditer(r"\b[A-Z][a-z]{2,}\b", cleaned))
    for idx, m in enumerate(words_with_pos):
        if idx == 0 and m.start() <= 2:
            continue
        tok = m.group(0)
        if tok not in _BENIGN_PROPER_WORDS:
            _add(tok)

    return entities


_GENERIC_HYPHEN_PREFIXES = {
    "multi", "non", "pre", "post", "sub", "cross", "self", "re", "co",
    "auto", "semi", "inter", "intra", "bi", "uni", "over", "under", "out", "in",
}
_GENERIC_HYPHEN_SUFFIXES = {
    "based", "aware", "free", "level", "scale", "wise", "only", "like",
    "driven", "bound", "reduction", "efficient", "specific", "oriented",
    "style", "grade", "bit", "step", "shot", "order", "rank", "head",
    "layer", "token", "window", "sparse", "dense", "trained", "tuned",
}
_DANGLING_OPENERS_RE = re.compile(
    r"^(?:Specifically|Furthermore|Additionally|Moreover|In\s+contrast|"
    r"However|Therefore|Thus|Consequently),\s+",
    re.IGNORECASE,
)


def _clean_dangling_opener(text: str) -> str:
    """Strip a dangling discourse transition when the leading sentence was dropped."""
    if not text:
        return text
    cleaned = _DANGLING_OPENERS_RE.sub("", text.lstrip(), count=1)
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def _hyphen_part_grounded(part: str, allowed_tokens: set[str]) -> bool:
    if (
        part in allowed_tokens
        or _light_stem(part) in allowed_tokens
        or part in _GENERIC_HYPHEN_PREFIXES
        or part in _GENERIC_HYPHEN_SUFFIXES
    ):
        return True
    if len(part) >= 6:
        stem5 = part[:5]
        return any(tok.startswith(stem5) for tok in allowed_tokens if len(tok) >= 5)
    return False


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences while preserving abbreviations and decimal numbers."""
    if not text or not text.strip():
        return []
    protected = text.strip()
    protected = re.sub(r"\b(e\.g|i\.e|et al|Fig|Tab|Eq|Sec|vs|Dr|Prof|p)\.", r"\1<DOT>", protected, flags=re.IGNORECASE)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    protected = re.sub(r"\[([^\]]+)\]", lambda m: "[" + m.group(1).replace(".", "<DOT>") + "]", protected)

    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'([\[])|\n+", protected)
    sentences = []
    for part in raw_parts:
        s = part.replace("<DOT>", ".").strip()
        s = re.sub(r"^[-*•]\s+", "", s).strip()
        if len(s) >= 12:
            sentences.append(s)
    return sentences


def split_report_sections(raw_report: str) -> dict[str, str]:
    text = (raw_report or "").strip()
    title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else "Technical Research Report"

    def _extract_section(header_pattern: str) -> str:
        m = re.search(
            rf"^##\s+{header_pattern}\s*\n(.*?)(?=\n##\s+|\Z)",
            text,
            flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
        )
        return m.group(1).strip() if m else ""

    return {
        "title": title,
        "executive_summary": _extract_section(r"Executive\s+Summary"),
        "detailed_analysis": _extract_section(r"Detailed(?:\s+Comparative)?\s+Analysis"),
    }


def _extract_arxiv_ids_from_text(text: str) -> set[str]:
    return set(re.findall(r"\b(\d{4}\.\d{4,5})\b", text or ""))


def verify_report_sentences(
    raw_report: str,
    claims: list[dict],
    evidence: list[dict],
    question: str = "",
) -> ReportVerificationResult:
    """Audit Executive Summary and Detailed Comparative Analysis sentence by sentence."""
    sections = split_report_sections(raw_report)
    claim_map: dict[str, dict] = {}
    for idx, c in enumerate(claims, 1):
        cid = c.get("id") or f"C{idx}"
        claim_map[cid.upper()] = c

    chunks_by_aid: dict[str, list[str]] = {}
    for ev in evidence or []:
        aid = str(ev.get("arxiv_id") or "").strip()
        if aid:
            chunks_by_aid.setdefault(aid, []).append(ev.get("text") or "")

    question_tokens = _extract_stemmed_tokens(question)
    question_numbers = _extract_numbers(question)

    total_sentences = 0
    kept_sentences = 0
    dropped: list[DroppedSentence] = []

    def _verify_section(section_name: str, section_text: str) -> str:
        nonlocal total_sentences, kept_sentences
        sents = split_sentences(section_text)
        kept_list: list[str] = []
        first_dropped = False

        for s_idx, sent in enumerate(sents):
            total_sentences += 1

            # Allow explicit abstention/gap statements without forcing a claim ID
            if _NEGATIVE_GAP_RE.search(sent):
                kept_sentences += 1
                kept_list.append(sent)
                continue

            cited_cids = _extract_claim_ids(sent)
            if not cited_cids:
                dropped.append(DroppedSentence(section_name, sent, "NO_CLAIM_ID"))
                if s_idx == 0:
                    first_dropped = True
                continue

            invalid_cids = [cid for cid in cited_cids if cid not in claim_map]
            if invalid_cids:
                dropped.append(DroppedSentence(section_name, sent, f"INVALID_CLAIM_ID:{','.join(invalid_cids)}"))
                if s_idx == 0:
                    first_dropped = True
                continue

            cited_claims = [claim_map[cid] for cid in cited_cids]
            pool_texts = []
            cited_aids: set[str] = set()
            for cc in cited_claims:
                pool_texts.append(cc.get("claim", ""))
                pool_texts.append(cc.get("evidence", ""))
                cited_aids |= _extract_arxiv_ids_from_text(cc.get("source", ""))

            for aid in cited_aids:
                pool_texts.extend(chunks_by_aid.get(aid, []))

            pool_blob = "\n".join(pool_texts)
            allowed_numbers = _extract_numbers(pool_blob) | question_numbers
            allowed_tokens = _extract_stemmed_tokens(pool_blob) | question_tokens

            sent_numbers = _extract_numbers(sent)
            ungrounded_nums = sorted(sent_numbers - allowed_numbers)
            if ungrounded_nums:
                dropped.append(
                    DroppedSentence(
                        section_name,
                        sent,
                        f"UNGROUNDED_NUMBER:{','.join(ungrounded_nums)}",
                        ungrounded_terms=ungrounded_nums,
                    )
                )
                if s_idx == 0:
                    first_dropped = True
                continue

            entities = _extract_technical_entities(sent)
            ungrounded_entities: list[str] = []
            for ent in entities:
                low = ent.lower()
                stem = _light_stem(low)
                matched = (low in allowed_tokens) or (stem in allowed_tokens)
                if not matched and "-" in low:
                    parts = [p for p in low.split("-") if len(p) >= 2]
                    if parts and all(_hyphen_part_grounded(p, allowed_tokens) for p in parts):
                        matched = True
                if not matched:
                    ungrounded_entities.append(ent)

            if ungrounded_entities:
                dropped.append(
                    DroppedSentence(
                        section_name,
                        sent,
                        f"UNGROUNDED_ENTITY:{','.join(ungrounded_entities[:4])}",
                        ungrounded_terms=ungrounded_entities[:4],
                    )
                )
                if s_idx == 0:
                    first_dropped = True
                continue

            kept_sentences += 1
            kept_list.append(sent)

        joined = " ".join(kept_list).strip()
        if first_dropped and joined:
            joined = _clean_dangling_opener(joined)
        return joined

    verified_summary = _verify_section("Executive Summary", sections["executive_summary"])
    verified_analysis = _verify_section("Detailed Comparative Analysis", sections["detailed_analysis"])
    ratio = (kept_sentences / total_sentences) if total_sentences > 0 else 0.0

    return ReportVerificationResult(
        title=sections["title"],
        verified_summary=verified_summary,
        verified_analysis=verified_analysis,
        total_sentences=total_sentences,
        kept_sentences=kept_sentences,
        grounded_sentence_ratio=round(ratio, 3),
        dropped=dropped,
    )


def format_claims_for_writer_prompt(claims: list[dict]) -> str:
    lines = []
    for idx, c in enumerate(claims, 1):
        cid = c.get("id") or f"C{idx}"
        claim_text = c.get("claim", "").strip()
        ev_text = c.get("evidence", "").strip()
        src = c.get("source", "").strip()
        lines.append(f"[{cid}] CLAIM: {claim_text}")
        if ev_text and ev_text.lower() != claim_text.lower():
            lines.append(f"     EVIDENCE: {ev_text}")
        lines.append(f"     SOURCE: {src}")
    return "\n".join(lines)


def build_deterministic_key_claims_section(claims: list[dict]) -> str:
    lines = ["## Key Verified Claims"]
    for idx, c in enumerate(claims, 1):
        cid = c.get("id") or f"C{idx}"
        claim_text = c.get("claim", "").strip()
        src = c.get("source", "").strip()
        lines.append(f"- **[{cid}]** {claim_text} {src}".strip())
    return "\n".join(lines)


def build_deterministic_evidence_gaps(
    uncovered_sub_questions: list[str] | None,
    dropped_sentences: list[DroppedSentence] | None,
) -> str:
    """Build Evidence Gaps deterministically from uncovered sub-questions and dropped draft sentences."""
    lines = ["## Evidence Gaps & Retrieval Scope"]
    bullets: list[str] = []

    if uncovered_sub_questions:
        for sq in uncovered_sub_questions:
            sq_clean = (sq or "").strip()
            if sq_clean:
                bullets.append(
                    f"- The retrieved context chunks did not provide sufficient verified evidence to answer: *{sq_clean}*."
                )

    if dropped_sentences:
        for d in dropped_sentences[:4]:
            snippet = re.sub(r"\s+", " ", d.sentence).strip()
            if len(snippet) > 140:
                snippet = snippet[:137].rstrip() + "..."
            bullets.append(
                f"- Unverified statement excluded from {d.section} ({d.reason}): \"{snippet}\""
            )

    if not bullets:
        lines.append(
            "Retrieval scope for this session is bounded to the specific arXiv pages cited in References."
        )
    else:
        lines.extend(bullets)
        lines.append(
            "- Retrieval scope for this session is bounded to the specific arXiv pages cited in References."
        )

    return "\n".join(lines)
