import re
import arxiv
from src.retrieval.embeddings import embed_query


def extract_arxiv_id(url_or_id: str) -> str:
    """Trích xuất mã định danh chuẩn arXiv ID (ví dụ: '2106.09685')."""
    clean = url_or_id.rstrip("/").split("/")[-1]
    # Bỏ hậu tố phiên bản như v1, v2 nếu có để làm ID gốc
    clean = re.sub(r"v\d+$", "", clean)
    return clean


def clean_query_string(query: str) -> str:
    """Dọn dẹp query: bỏ gạch dưới, bỏ ký tự đặc biệt thừa."""
    cleaned = query.replace("_", " ")
    cleaned = re.sub(r"[^\w\s\-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Tính cosine similarity giữa 2 vectors."""
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = sum(a * a for a in v1) ** 0.5
    norm2 = sum(b * b for b in v2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def search_papers(
    query: str,
    reference_question: str = "",
    max_results: int = 5,
    min_abstract_similarity: float = 0.40,
) -> list[dict]:
    """
    Tìm papers trên arXiv:
    1. Giới hạn danh mục AI/NLP: cat:cs.CL OR cat:cs.LG OR cat:cs.AI.
    2. Dọn sạch query.
    3. Lọc bỏ các paper lạc đề bằng cách đo tương đồng cosine giữa tóm tắt (abstract) và câu hỏi nghiên cứu.
    """
    clean_q = clean_query_string(query)
    if not clean_q:
        return []

    # Định dạng query ArXiv với bộ lọc category
    # Dùng syntax chuẩn arXiv: ti:... OR abs:... kết hợp category
    category_filter = "(cat:cs.CL OR cat:cs.LG OR cat:cs.AI)"
    search_query = f"{clean_q} AND {category_filter}"

    client = arxiv.Client()
    search = arxiv.Search(
        query=search_query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    ref_vector = embed_query(reference_question) if reference_question else None

    results = []
    try:
        raw_papers = list(client.results(search))
    except Exception as e:
        print(f"[ArXiv Search] Lỗi tìm kiếm với query '{search_query}': {e}")
        # Fallback query đơn giản nếu syntax lỗi
        search = arxiv.Search(
            query=clean_q,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        raw_papers = list(client.results(search))

    for paper in raw_papers:
        arxiv_id = extract_arxiv_id(paper.entry_id)
        abstract = paper.summary.replace("\n", " ").strip()

        # Kiểm tra độ liên quan ngữ nghĩa của Abstract với câu hỏi gốc
        similarity = 1.0
        if ref_vector:
            abs_vector = embed_query(f"{paper.title}: {abstract[:500]}")
            similarity = cosine_similarity(ref_vector, abs_vector)

            # Nếu độ tương đồng quá thấp -> Bỏ qua bài viết lạc đề
            if similarity < min_abstract_similarity:
                print(f"  [ArXiv Filter] Bỏ qua paper lạc đề (Sim: {similarity:.3f} < {min_abstract_similarity}): '{paper.title}'")
                continue

        results.append({
            "arxiv_id": arxiv_id,
            "title": paper.title.replace("\n", " ").strip(),
            "authors": [a.name for a in paper.authors],
            "abstract": abstract,
            "url": paper.entry_id,
            "published": paper.published.strftime("%Y-%m-%d"),
            "categories": paper.categories,
            "abstract_similarity": round(similarity, 3),
        })

    return results


if __name__ == "__main__":
    res = search_papers("LoRA fine-tuning", reference_question="Explain LoRA and its trade-offs", max_results=3)
    for p in res:
        print(f"[{p['arxiv_id']}] {p['title']} (Sim: {p['abstract_similarity']})")
