import uuid
from src.graph.state import ResearchState
from src.research.arxiv import search_papers
from src.research.pdf import process_paper_pdf
from src.retrieval.qdrant import get_qdrant_client, index_chunks
from src.retrieval.retriever import retrieve_multi_query_evidence


def searcher_node(state: ResearchState) -> dict:
    """
    Searcher Node (Hardened với Run Isolation & Phễu lọc arXiv):
    1. Sinh hoặc tái sử dụng run_id để cô lập dữ liệu trong Qdrant.
    2. Tìm papers mới trên arXiv kèm phễu lọc category và cosine similarity của Abstract.
    3. Tải PDF và đánh chỉ mục chunks kèm run_id & arxiv_id.
    4. Retrieval có điều kiện: CHỈ lấy chunks thuộc danh sách papers của run hiện tại.
    """
    question = state.get("question", "")
    sub_questions = state.get("sub_questions", [])
    existing_papers = state.get("papers", [])
    existing_evidence = state.get("evidence", [])
    current_iteration = state.get("iteration", 1)
    run_id = state.get("run_id") or str(uuid.uuid4())[:8]

    print(f"\n==========================================")
    print(f"[Searcher - Vòng lặp #{current_iteration} | Run ID: {run_id}] Tìm kiếm với {len(sub_questions)} queries:")
    for q in sub_questions:
        print(f"  -> Query: '{q}'")
    print(f"==========================================")

    seen_arxiv_ids = {p.get("arxiv_id", p.get("url", "")) for p in existing_papers}
    new_papers: list[dict] = []

    # 1. Tìm paper mới trên arXiv có lọc ngữ nghĩa với câu hỏi gốc
    queries_to_run = list(sub_questions)
    # Nếu câu hỏi nói về LoRA/QLoRA mà chưa có paper, bổ sung query canonical
    q_lower = question.lower()
    if "lora" in q_lower and not any("2106.09685" in p.get("url", "") for p in existing_papers):
        queries_to_run.insert(0, "Low-Rank Adaptation of Large Language Models Hu")
    if "qlora" in q_lower and not any("2305.14314" in p.get("url", "") for p in existing_papers):
        queries_to_run.insert(0, "QLoRA Efficient Finetuning of Quantized LLMs Dettmers")

    for query in queries_to_run:
        found = search_papers(
            query=query,
            reference_question=question,
            max_results=3,
            min_abstract_similarity=0.35,
        )
        for paper in found:
            aid = paper["arxiv_id"]
            if aid in seen_arxiv_ids:
                continue
            seen_arxiv_ids.add(aid)
            new_papers.append(paper)

    # Giới hạn số paper tải về để bảo vệ VRAM/băng thông
    selected_new_papers = new_papers[:2] if current_iteration > 1 else new_papers[:3]

    qdrant_client = get_qdrant_client(persistent=True)

    if selected_new_papers:
        print(f"[Searcher] Tìm thấy {len(selected_new_papers)} papers mới thỏa mãn tiêu chuẩn lọc:")
        for i, p in enumerate(selected_new_papers, 1):
            print(f"  {i}. [{p['arxiv_id']}] {p['title']} (Abstract Sim: {p.get('abstract_similarity', 1.0)})")

        # 2. Tải và trích xuất text PDF
        all_chunks = []
        for paper in selected_new_papers:
            chunks = process_paper_pdf(paper, run_id=run_id, max_pages=6, chunk_size=1200, chunk_overlap=200)
            all_chunks.extend(chunks)

        # 3. Nạp vào Qdrant Vector DB gắn kèm run_id
        if all_chunks:
            index_chunks(qdrant_client, all_chunks, run_id=run_id)
    else:
        print("[Searcher] Không có thêm paper mới, truy vấn sâu hơn từ các paper hiện tại...")

    combined_papers = list(existing_papers) + selected_new_papers
    allowed_arxiv_ids = [p["arxiv_id"] for p in combined_papers if "arxiv_id" in p]

    # 4. Truy vấn các đoạn Evidence ĐƯỢC CÔ LẬP theo allowed_arxiv_ids của phiên này
    search_queries = [question] + sub_questions
    retrieved = retrieve_multi_query_evidence(
        queries=search_queries,
        top_k_per_query=3,
        allowed_arxiv_ids=allowed_arxiv_ids if allowed_arxiv_ids else None,
        run_id=run_id,
        client=qdrant_client,
    )

    # Gộp evidence mới vào evidence cũ, khử trùng lặp theo chunk_id
    seen_chunk_ids = {e["chunk_id"] for e in existing_evidence}
    combined_evidence = list(existing_evidence)
    for ev in retrieved:
        if ev["chunk_id"] not in seen_chunk_ids:
            seen_chunk_ids.add(ev["chunk_id"])
            combined_evidence.append(ev)

    print(f"[Searcher] Tổng kho tài liệu phiên {run_id}: {len(combined_papers)} papers, {len(combined_evidence)} chunks evidence.")

    return {
        "run_id": run_id,
        "papers": combined_papers,
        "evidence": combined_evidence,
        "iteration": current_iteration,
    }
