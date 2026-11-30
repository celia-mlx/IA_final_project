"""ChromaDB persistante : ajout de chunks + recherche top-k par vecteur."""
from __future__ import annotations

import hashlib

import chromadb

from . import config

_client = None

"""
Elle range chaque chunk avec son vecteur et son origine, puis retrouve les plus proches d'un vecteur donné. 
Elle est persistante ie les données sont écrites sur disque dans chroma/, donc elles survivent à un redémarrage
"""

"""
get_collection() ouvre la base. 
L'option hnsw:space: cosine fait que la distance mesure la ressemblance de sens.
"""

def get_collection():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    # cosine : distance = 1 - similarité cosinus
    return _client.get_or_create_collection(
        name=config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )

"""
count(), list_sources() et delete_source() servent à l'interface et à la gestion de l'index.
"""
def count() -> int:
    return get_collection().count()


def list_sources() -> list[str]:
    data = get_collection().get(include=["metadatas"])
    return sorted({m["source"] for m in data["metadatas"]})


def delete_source(source: str) -> None:
    get_collection().delete(where={"source": source})


"""
add_chunks(source, title, chunks, vectors) supprime d'abord les anciens chunks du même fichier, 
puis ajoute les nouveaux. Réindexer un film ne crée donc pas de doublons
"""
def add_chunks(source: str, title: str, chunks: list[str], vectors: list[list[float]]) -> int:
    """Remplace les chunks existants de `source` (réindexation idempotente)."""
    col = get_collection()
    col.delete(where={"source": source})
    if not chunks:
        return 0
    digest = hashlib.md5(source.encode()).hexdigest()[:8]
    col.add(
        ids=[f"{digest}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=vectors,  # vecteurs Google AI
        metadatas=[
            {"source": source, "title": title, "chunk_index": i} for i in range(len(chunks))
        ],
    )
    return len(chunks)

"""
query(vector, top_k, source) renvoie les top_k chunks les plus proches. Le score vaut 1 − distance, donc plus il est proche de 1, 
plus le chunk ressemble à la question. Le paramètre source limite la recherche à un seul fichier
"""
def query(vector: list[float], top_k: int, source: str | None = None) -> list[dict]:
    col = get_collection()
    n = col.count()
    if n == 0:
        return []
    res = col.query(
        query_embeddings=[vector],
        n_results=min(top_k, n),
        where={"source": source} if source else None,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for id_, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append(
            {
                "id": id_,
                "source": meta["source"],
                "title": meta.get("title", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "text": doc,
                "score": round(1.0 - dist, 4),
            }
        )
    return hits
