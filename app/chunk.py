"""Partición de texto en chunks con solapamiento (overlap) y lectura de archivos."""

from pathlib import Path
from pypdf import PdfReader


def extract_text_from_file(file_path: Path) -> str:
    """Extrae texto plano de archivos .txt, .md o .pdf."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    return file_path.read_text(encoding="utf-8", errors="ignore").strip()


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> list[str]:
    """Divide un texto en fragmentos de `chunk_size` palabras con `overlap` palabras compartidas."""
    words = text.split()
    if not words:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size debe ser mayor que overlap")

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size])
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks