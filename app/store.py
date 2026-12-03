"""Almacenamiento vectorial persistente con ChromaDB (similitud coseno)."""

import chromadb
from app.config import CHROMA_DIR, COLLECTION_NAME


def get_collection():
    """Obtiene o crea la colección persistente configurada con distancia coseno."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def check_chroma_health() -> dict:
    """Comprueba que ChromaDB responde y devuelve el total de chunks."""
    col = get_collection()
    return {"status": "ok", "collection": COLLECTION_NAME, "total_chunks": col.count()}


def upsert_chunks(
    ids: list[str],
    documents: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
) -> None:
    """Inserta o actualiza chunks con sus vectores precalculados por Google AI."""
    if not ids:
        return
    col = get_collection()
    col.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )


def query_top_k(
    query_embedding: list[float],
    top_k: int = 4,
    source_filter: str | None = None,
) -> list[dict]:
    """Busca los top-k chunks más cercanos y convierte distancia coseno a score [0, 1]."""
    col = get_collection()
    total = col.count()
    if total == 0:
        return []

    kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, total),
        "include": ["documents", "metadatas", "distances"],
    }
    if source_filter:
        kwargs["where"] = {"source": source_filter}

    res = col.query(**kwargs)
    if not res["ids"] or not res["ids"][0]:
        return []

    hits: list[dict] = []
    for doc_id, doc, meta, dist in zip(
        res["ids"][0],
        res["documents"][0],
        res["metadatas"][0],
        res["distances"][0],
    ):
        similarity = max(0.0, min(1.0, 1.0 - float(dist)))
        hits.append(
            {
                "id": doc_id,
                "source": meta.get("source", "desconocido"),
                "title": meta.get("title", meta.get("source", "")),
                "chunk_index": meta.get("chunk_index", 0),
                "text": doc,
                "score": round(similarity, 4),
            }
        )
    return hits