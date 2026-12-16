import logging
import os
import re
from pathlib import Path
import httpx
from pypdf import PdfReader
from src.research.arxiv import extract_arxiv_id

# Tắt cảnh báo ồn ào 'fontTools is required...' khi pypdf đọc font toán học CFF Type1
logging.getLogger("pypdf").setLevel(logging.ERROR)

# Thư mục lưu PDF tạm thời trên máy
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "papers"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MAX_PAGES = 12
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    """Đọc biến môi trường dạng số nguyên, fallback an toàn nếu giá trị không hợp lệ."""
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return max(value, minimum)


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


def _normalize_page_text(text: str) -> str:
    """
    Chuẩn hóa text trích xuất từ PDF nhưng GIỮ ranh giới đoạn văn (\\n\\n).

    - Nối các dòng bị PDF ngắt giữa câu (single newline) thành khoảng trắng.
    - Giữ blank line để chunk_text có thể pack theo paragraph.
    - Sửa hyphen ngắt dòng kiểu "informa-\\ntion" -> "information".
    """
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Single newline = line-wrap của PDF, không phải đoạn văn mới.
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_oversized_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Cắt một paragraph quá dài tại ranh giới câu; hard-split nếu một câu vẫn quá dài."""
    paragraphs = re.split(r"(?<=[.!?;:])\s+", paragraph)
    segments: list[str] = []
    current = ""

    for sentence in paragraphs:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > chunk_size:
            if current:
                segments.append(current)
                current = ""
            segments.extend(
                sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size)
            )
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current)
            current = sentence

    if current:
        segments.append(current)
    return segments


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Cắt text thành các chunk ngữ cảnh đầy đủ:
    1. Ưu tiên pack nguyên paragraph (ranh giới \\n\\n) vào cùng một chunk.
    2. Paragraph quá dài được cắt tại ranh giới câu, rồi mới hard-split.
    3. Chunk mới giữ overlap ký tự từ chunk trước (snap về ranh giới từ).
    """
    chunk_size = max(int(chunk_size), 1)
    chunk_overlap = max(min(int(chunk_overlap), chunk_size - 1), 0)

    normalized = _normalize_page_text(text)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]
    if not paragraphs:
        return []

    segments: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            segments.append(paragraph)
        else:
            segments.extend(_split_oversized_paragraph(paragraph, chunk_size))

    chunks: list[str] = []
    current = ""

    for segment in segments:
        candidate = f"{current}\n\n{segment}" if current else segment
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current.strip())
            overlap = current[-chunk_overlap:] if chunk_overlap > 0 else ""
        else:
            overlap = ""

        if overlap:
            # Tránh bắt đầu chunk bằng nửa từ.
            first_space = overlap.find(" ")
            if first_space != -1:
                overlap = overlap[first_space + 1 :]
            overlap = overlap.strip()

        # Giữ overlap nhiều nhất có thể mà không vượt chunk_size.
        max_tail = chunk_size - len(segment) - 1
        if overlap and max_tail > 0:
            tail = overlap[-min(len(overlap), max_tail) :].strip()
            first_space = tail.find(" ")
            if first_space != -1:
                tail = tail[first_space + 1 :]
            if tail:
                current = f"{tail} {segment}".strip()
            else:
                current = segment
        else:
            current = segment

    if current.strip():
        chunks.append(current.strip())

    return chunks


def process_paper_pdf(
    paper: dict,
    run_id: str = "",
    max_pages: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Tải PDF, trích xuất text từng trang và băm thành các chunks kèm metadata và arxiv_id.

    max_pages=None sẽ đọc từ PDF_MAX_PAGES (mặc định 12) để không cắt mất phần
    kiến trúc/định tuyến thường nằm ở trang 4-9 của các paper MoE/Transformer.
    """
    arxiv_url = paper.get("url", "")
    title = paper.get("title", "")
    arxiv_id = paper.get("arxiv_id") or extract_arxiv_id(arxiv_url)

    if max_pages is None:
        max_pages = _env_int("PDF_MAX_PAGES", DEFAULT_MAX_PAGES)
    max_pages = max(int(max_pages), 1)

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
            page_text = (page.extract_text() or "").encode("utf-8", errors="ignore").decode("utf-8")
            cleaned_text = _normalize_page_text(page_text)

            if len(cleaned_text) < 100:
                continue

            text_snippets = chunk_text(
                cleaned_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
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

    print(
        f"  [PDF] Đã trích xuất {len(all_chunks)} chunks "
        f"(size={chunk_size}, pages={num_pages}) từ '{title[:35]}...'"
    )
    return all_chunks
