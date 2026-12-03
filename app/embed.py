"""Cliente único de embeddings de Google AI (gemini-embedding-001)."""

from google import genai
from google.genai import types

from app.config import GOOGLE_API_KEY, EMBEDDING_MODEL


def _get_client() -> genai.Client:
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "Falta GOOGLE_API_KEY en el entorno (.env). "
            "Obtén una clave en https://aistudio.google.com/apikey"
        )
    return genai.Client(api_key=GOOGLE_API_KEY)


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Genera vectores de embedding con Google AI para una lista de textos.

    task_type:
      - RETRIEVAL_DOCUMENT para los chunks que se indexan
      - RETRIEVAL_QUERY para las preguntas
    """
    if not texts:
        return []
    client = _get_client()
    vectors: list[list[float]] = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend([emb.values for emb in response.embeddings])
    return vectors


def embed_query(query: str) -> list[float]:
    """Genera el vector de una pregunta con el MISMO modelo (task_type de consulta)."""
    return embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
