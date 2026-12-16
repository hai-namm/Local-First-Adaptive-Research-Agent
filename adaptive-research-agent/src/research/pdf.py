import logging
import os
from pathlib import Path
import re

import httpx
from pypdf import PdfReader

from src.research.arxiv import extract_arxiv_id

# Suppress noisy pypdf fontTools warnings on Type1 math fonts
logging.getLogger("pypdf").setLevel(logging.ERROR)

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "papers"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MAX_PAGES = 12
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return max(value, minimum)


def get_pdf_url(arxiv_url: str) -> str:
    paper_id = extract_arxiv_id(arxiv_url)
    return f"https://arxiv.org/pdf/{paper_id}.pdf"


def download_pdf(arxiv_url: str) -> Path:
    """Download arXiv PDF into local cache if not already present."""
    paper_id = extract_arxiv_id(arxiv_url)
    safe_name = re.sub(r"[^\w\-.]", "_", paper_id) + ".pdf"
    file_path = DATA_DIR / safe_name

    if file_path.exists() and file_path.stat().st_size > 1024:
        return file_path

    pdf_url = get_pdf_url(arxiv_url)
    print(f"  [PDF] Downloading: {pdf_url} ...")

    headers = {"User-Agent": "LocalResearchAgent/1.0"}
    with httpx.Client(timeout=45.0, follow_redirects=True) as client:
        response = client.get(pdf_url, headers=headers)
        response.raise_for_status()
        file_path.write_bytes(response.content)

    return file_path


def _normalize_page_text(text: str) -> str:
    """Join wrapped lines and hyphenations while preserving paragraph blank lines."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_oversized_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?;:])\s+", paragraph)
    segments: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > chunk_size:
            if current:
                segments.append(current)
                current = ""
            segments.extend(sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size))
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
    """Pack paragraphs up to chunk_size with word-aligned character overlap."""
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

        overlap = ""
        if current:
            chunks.append(current.strip())
            if chunk_overlap > 0:
                overlap = current[-chunk_overlap:]
                first_space = overlap.find(" ")
                if first_space != -1:
                    overlap = overlap[first_space + 1 :]
                overlap = overlap.strip()

        max_tail = chunk_size - len(segment) - 1
        if overlap and max_tail > 0:
            tail = overlap[-min(len(overlap), max_tail) :].strip()
            first_space = tail.find(" ")
            if first_space != -1:
                tail = tail[first_space + 1 :]
            current = f"{tail} {segment}".strip() if tail else segment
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
    """Download and extract sanitized page chunks tagged with run_id and arxiv_id."""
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
        print(f"  [PDF Error] Failed reading {arxiv_url}: {e}")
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

            for i, snippet in enumerate(chunk_text(cleaned_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)):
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
            print(f"  [PDF Warning] Failed extracting page {page_num + 1}: {err}")

    print(f"  [PDF] Extracted {len(all_chunks)} chunks (size={chunk_size}, pages={num_pages}) from '{title[:35]}...'")
    return all_chunks
