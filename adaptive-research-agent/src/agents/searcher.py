import re
import time
import uuid

from src.graph.state import ResearchState
from src.research.arxiv import search_papers
from src.research.entity_extractor import extract_key_phrases
from src.research.pdf import process_paper_pdf
from src.retrieval.qdrant import get_qdrant_client, index_chunks
from src.retrieval.retriever import retrieve_multi_query_evidence


def has_unmatched_distinctive_entity(
    question: str,
    papers: list[dict],
    evidence: list[dict],
) -> list[str]:
    """
    Detect distinctive targets (quoted titles or alphanumeric hyphenated IDs)
    when NONE of them appear anywhere in retrieved papers or chunks.
    Returns all targets when all are missing; otherwise returns [].
    """
    quoted_titles = [
        m.strip()
        for m in re.findall(r"['\"]([^'\"]{4,120})['\"]", question or "")
        if m.strip()
    ]
    hyphen_ids = [
        m.strip()
        for m in re.findall(r"\b[A-Za-z][A-Za-z0-9]*-[A-Za-z0-9]+\b", question or "")
        if any(c.isupper() for c in m) and len(m.strip()) >= 5
    ]
    distinctive_targets: list[str] = []
    seen: set[str] = set()
    for t in quoted_titles + hyphen_ids:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            distinctive_targets.append(t)

    if not distinctive_targets:
        return []

    corpus_blob = " ".join(
        [(p.get("title") or "") + " " + (p.get("abstract") or "") for p in (papers or [])]
        + [ev.get("text") or "" for ev in (evidence or [])]
    ).lower()

    missing = [t for t in distinctive_targets if t.lower() not in corpus_blob]
    if len(missing) == len(distinctive_targets):
        return missing
    return []


def searcher_node(state: ResearchState) -> dict:
    """
    Search arXiv/OpenAlex for foundational papers, ingest PDF chunks into Qdrant
    isolated by run_id, and retrieve top evidence chunks via hybrid RRF + MMR.
    """
    question = state.get("question", "")
    search_t0 = time.monotonic()
    key_terms = state.get("key_terms", [])
    sub_questions = state.get("sub_questions", [])
    existing_papers = state.get("papers", [])
    existing_evidence = state.get("evidence", [])
    current_iteration = state.get("iteration", 1)
    run_id = state.get("run_id") or str(uuid.uuid4())[:8]

    if not key_terms:
        key_terms = extract_key_phrases(question)

    # On re-search iterations, follow Critic's suggested queries instead of repeating initial terms.
    if current_iteration > 1 and sub_questions:
        active_terms = [q.strip(' "\'') for q in sub_questions if q.strip()]
        fallback_terms = key_terms
    else:
        active_terms = key_terms
        fallback_terms = sub_questions

    print(f"[Searcher] Run ID: {run_id} | Iteration #{current_iteration} | Search terms: {active_terms}")

    seen_arxiv_ids = {p.get("arxiv_id", p.get("url", "")) for p in existing_papers}
    new_papers: list[dict] = []

    top_k_target = 4 if current_iteration == 1 else 2
    found_papers, retrieval_diag = search_papers(
        key_terms=active_terms,
        reference_question=question,
        fallback_queries=fallback_terms,
        per_query=15,
        top_k=top_k_target,
        min_sim=0.32,
    )

    print(f"[Searcher] Diagnostics: raw_unique={retrieval_diag.get('raw_unique')}, kept={retrieval_diag.get('kept')}")

    for paper in found_papers:
        aid = paper["arxiv_id"]
        if aid not in seen_arxiv_ids:
            seen_arxiv_ids.add(aid)
            new_papers.append(paper)

    selected_new_papers = new_papers[:top_k_target]
    qdrant_client = get_qdrant_client(persistent=True)

    if selected_new_papers:
        print(f"[Searcher] Found {len(selected_new_papers)} new paper(s):")
        for i, p in enumerate(selected_new_papers, 1):
            print(f"  {i}. [{p['arxiv_id']}] {p['title']} (Abstract Sim: {p.get('abstract_similarity', 1.0)})")

        all_chunks = []
        for paper in selected_new_papers:
            all_chunks.extend(process_paper_pdf(paper, run_id=run_id))

        if all_chunks:
            index_chunks(qdrant_client, all_chunks, run_id=run_id)
    else:
        print("[Searcher] No additional papers matched; querying existing session papers...")

    combined_papers = list(existing_papers) + selected_new_papers
    allowed_arxiv_ids = [p["arxiv_id"] for p in combined_papers if "arxiv_id" in p]

    # Add generic method/architecture chunk queries so body sections compete fairly with page-1 abstracts.
    focus_phrase = " ".join(key_terms[:3]).strip() or question
    method_chunk_queries = [
        f"{focus_phrase} method architecture mechanism algorithm formulation",
        f"{focus_phrase} equations components implementation details",
    ]
    paper_priors = {
        p["arxiv_id"]: {
            "cited_by_count": int(p.get("cited_by_count", 0) or 0),
            "abstract_similarity": float(p.get("abstract_similarity", 0.5) or 0.5),
        }
        for p in combined_papers
        if p.get("arxiv_id")
    }
    tier = str(state.get("model_tier", "LOCAL") or "LOCAL").upper()
    max_chunks = 10 if tier == "LOCAL" else 14
    search_queries = [question] + key_terms + sub_questions + method_chunk_queries
    retrieved = retrieve_multi_query_evidence(
        queries=search_queries,
        top_k_per_query=4,
        allowed_arxiv_ids=allowed_arxiv_ids if allowed_arxiv_ids else None,
        run_id=run_id,
        client=qdrant_client,
        max_total_chunks=max_chunks,
        paper_priors=paper_priors,
    )

    seen_chunk_ids = {e["chunk_id"] for e in existing_evidence}
    combined_evidence = list(existing_evidence)
    for ev in retrieved:
        if ev["chunk_id"] not in seen_chunk_ids:
            seen_chunk_ids.add(ev["chunk_id"])
            combined_evidence.append(ev)

    print(f"[Searcher] Session {run_id} corpus: {len(combined_papers)} papers, {len(combined_evidence)} chunks.")

    elapsed_search = round(time.monotonic() - search_t0, 2)
    prev_search_latency = float(state.get("search_latency_s", 0.0) or 0.0)

    out: dict = {
        "run_id": run_id,
        "papers": combined_papers,
        "evidence": combined_evidence,
        "iteration": current_iteration,
        "retrieval_diag": retrieval_diag,
        "search_latency_s": round(prev_search_latency + elapsed_search, 2),
    }

    unmatched = has_unmatched_distinctive_entity(question, combined_papers, combined_evidence)
    if unmatched:
        print(f"[Searcher] Early abstention gate triggered: no retrieved paper matches {unmatched}.")
        out["critic_status"] = "ABSTAIN"
        out["claims"] = []

    return out
