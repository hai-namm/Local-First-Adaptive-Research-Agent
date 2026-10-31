import re
from pathlib import Path
import httpx
from pypdf import PdfReader
from src.research.arxiv import extract_arxiv_id

# Thư mục lưu PDF tạm thời trên máy
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "papers"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_pdf_url(arxiv_url: str) -> str:
    """Chuyển link abs thành link pdf trực tiếp của arXiv."""
    paper_id = extract_arxiv_id(arxiv_url)
    return f"https://arxiv.org/pdf/{paper_id}.pdf"


def download_pdf(arxiv_url: str) -> Path:
    """Tải file PDF từ arXiv về ổ cứng nếu chưa có."""
    paper_id = extract_arxiv_id(arxiv_url)
    safe_name = re.sub(r"[^\w\-.]", "_", paper_id) + ".pdf"
    file_path = DATA_DIR / safe_name

    if file_path.exists() and file_path.stat().st_size > 1024:
        return file_path

    pdf_url = get_pdf_url(arxiv_url)
    print(f"  [PDF] Đang tải: {pdf_url} ...")

    headers = {"User-Agent": "LocalResearchAgent/1.0 (Educational research bot)"}
    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        response = client.get(pdf_url, headers=headers)
        response.raise_for_status()
        file_path.write_bytes(response.content)

    return file_path


def chunk_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> list[str]:
    """
    Cắt một đoạn văn dài thành các chunks ngữ cảnh đầy đủ (~1200 ký tự / ~200-250 từ).
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - chunk_overlap
    return chunks


def process_paper_pdf(
    paper: dict,
    run_id: str = "",
    max_pages: int = 8,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[dict]:
    """Tải PDF, trích xuất text từng trang và băm thành các chunks kèm metadata và arxiv_id."""
    arxiv_url = paper.get("url", "")
    title = paper.get("title", "")
    arxiv_id = paper.get("arxiv_id") or extract_arxiv_id(arxiv_url)

    try:
        pdf_path = download_pdf(arxiv_url)
        reader = PdfReader(pdf_path)
    except Exception as e:
        print(f"  [PDF Error] Không thể tải/đọc {arxiv_url}: {e}")
        return []

    all_chunks = []
    num_pages = min(len(reader.pages), max_pages)

    for page_num in range(num_pages):
        try:
            page = reader.pages[page_num]
            page_text = page.extract_text() or ""
            cleaned_text = " ".join(page_text.split())

            if len(cleaned_text) < 100:
                continue

            text_snippets = chunk_text(cleaned_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for i, snippet in enumerate(text_snippets):
                all_chunks.append({
                    "chunk_id": f"{arxiv_id}_p{page_num + 1}_c{i + 1}",
                    "arxiv_id": arxiv_id,
                    "paper_id": arxiv_id,
                    "run_id": run_id,
                    "title": title,
                    "url": arxiv_url,
                    "page": page_num + 1,
                    "text": snippet,
                })
        except Exception as err:
            print(f"  [PDF Warning] Lỗi đọc trang {page_num + 1}: {err}")
            continue

    print(f"  [PDF] Đã trích xuất {len(all_chunks)} chunks (size={chunk_size}) từ '{title[:35]}...'")
    return all_chunks
