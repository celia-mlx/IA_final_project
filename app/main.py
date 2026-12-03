"""API FastAPI para el sistema RAG de críticas de cine (Muchocine)."""

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.chunk import chunk_text, extract_text_from_file
from app.config import CHUNK_OVERLAP, CHUNK_WORDS, DATA_DIR, DEFAULT_TOP_K, MIN_SCORE
from app.embed import embed_query, embed_texts
from app.generate import generate_grounded_answer
from app.store import check_chroma_health, query_top_k, upsert_chunks

app = FastAPI(
    title="RAG Críticas de Cine (Muchocine)",
    description="API FastAPI con ChromaDB y Google AI (embeddings + Gemini) para análisis de críticas de cine.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestFolderRequest(BaseModel):
    folder_path: str = Field(default=DATA_DIR, description="Ruta local de la carpeta con documentos")
    chunk_words: int = Field(default=CHUNK_WORDS, ge=50, le=1000)
    overlap: int = Field(default=CHUNK_OVERLAP, ge=0, le=300)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pregunta en español sobre las críticas")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=15)
    min_score: float = Field(default=MIN_SCORE, ge=0.0, le=1.0)
    source: Optional[str] = Field(default=None, description="Filtro opcional por nombre de archivo")


class CitationItem(BaseModel):
    id: str
    source: str
    title: str
    chunk_index: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationItem]
    abstained: bool


def _index_file_paths(file_paths: list[Path], chunk_words: int, overlap: int) -> tuple[int, int]:
    all_ids: list[str] = []
    all_docs: list[str] = []
    all_metas: list[dict] = []
    docs_count = 0

    for fp in file_paths:
        if fp.suffix.lower() not in {".txt", ".md", ".pdf"}:
            continue
        raw_text = extract_text_from_file(fp)
        if not raw_text:
            continue
        chunks = chunk_text(raw_text, chunk_size=chunk_words, overlap=overlap)
        if not chunks:
            continue
        docs_count += 1
        title = fp.stem.replace("_", " ").title()
        for idx, ch in enumerate(chunks):
            all_ids.append(f"{fp.name}::chunk_{idx}")
            all_docs.append(f"{title}\n{ch}")
            all_metas.append(
                {
                    "source": fp.name,
                    "title": title,
                    "chunk_index": idx,
                }
            )

    if not all_docs:
        return 0, 0

    embeddings = embed_texts(all_docs)
    upsert_chunks(ids=all_ids, documents=all_docs, embeddings=embeddings, metadatas=all_metas)
    return docs_count, len(all_docs)


@app.get("/health")
def health():
    """Verifica que la API está activa y comprueba el estado de ChromaDB."""
    try:
        chroma_info = check_chroma_health()
        return {"status": "healthy", "chromadb": chroma_info}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"ChromaDB no disponible: {exc}")


@app.post("/ingest")
async def ingest_files(files: list[UploadFile] = File(...)):
    """Recibe archivos subidos desde Streamlit (.txt, .md, .pdf), los fragmenta,
    genera embeddings con Google AI y los persiste en ChromaDB.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No se enviaron archivos.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_upload_"))
    saved_paths: list[Path] = []
    try:
        for upload in files:
            safe_name = Path(upload.filename or "documento.txt").name
            dest = tmp_dir / safe_name
            content = await upload.read()
            dest.write_bytes(content)
            saved_paths.append(dest)

        docs_indexed, chunks_indexed = _index_file_paths(saved_paths, CHUNK_WORDS, CHUNK_OVERLAP)
        return {
            "message": "Ingesta completada correctamente.",
            "documents_indexed": docs_indexed,
            "chunks_indexed": chunks_indexed,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error durante la ingesta: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/ingest/folder")
def ingest_folder(payload: IngestFolderRequest):
    """Indexa todos los documentos (.md, .txt, .pdf) de una carpeta local (por defecto data/)."""
    folder = Path(payload.folder_path)
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Carpeta no encontrada: {folder}")

    paths = sorted(folder.glob("*"))
    try:
        docs_indexed, chunks_indexed = _index_file_paths(paths, payload.chunk_words, payload.overlap)
        return {
            "message": f"Carpeta '{folder.name}' indexada.",
            "documents_indexed": docs_indexed,
            "chunks_indexed": chunks_indexed,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error indexando carpeta: {exc}")


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest):
    """Vectoriza la pregunta con Google AI, recupera top-k en ChromaDB y genera respuesta con Gemini."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    try:
        q_vec = embed_query(question)
        hits = query_top_k(q_vec, top_k=payload.top_k, source_filter=payload.source)
        result = generate_grounded_answer(
            question=question,
            retrieved_chunks=hits,
            min_score=payload.min_score,
        )
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Error al consultar el pipeline RAG: {exc}")
