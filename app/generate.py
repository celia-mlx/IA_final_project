"""Generación con Gemini: respuesta anclada, citas [n] y abstención estricta."""

import logging
import time

from google import genai
from google.genai import types

from app.config import ABSTAIN_MESSAGE, GENERATION_MODEL, GOOGLE_API_KEY, MIN_SCORE

log = logging.getLogger("rag")

SYSTEM_INSTRUCTION = (
    "Eres un asistente experto en cine. Respondes SIEMPRE en español. "
    "Respondes ÚNICAMENTE con la información explícita de los fragmentos numerados "
    "que se te entregan. No uses conocimiento propio ni inventes datos. "
    "Cita las fuentes con [1], [2], etc. justo después de cada afirmación. "
    "Si los fragmentos no contienen la respuesta (por ejemplo, la pregunta trata de "
    "cocina, deportes u otra película que no aparece en el contexto), responde "
    f"EXACTAMENTE: {ABSTAIN_MESSAGE}"
)


def _is_abstention(text: str) -> bool:
    low = text.lower().strip()
    return (not low) or ABSTAIN_MESSAGE.lower() in low or low.startswith("no tengo evidencia")


def generate_grounded_answer(
    question: str,
    retrieved_chunks: list[dict],
    min_score: float = MIN_SCORE,
) -> dict:
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "Falta GOOGLE_API_KEY en el entorno (.env). "
            "Obtén una clave en https://aistudio.google.com/apikey"
        )

    # 1. Abstención por umbral de similitud
    if not retrieved_chunks:
        return {"answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True}

    top_score = max(c["score"] for c in retrieved_chunks)
    if top_score < min_score:
        return {"answer": ABSTAIN_MESSAGE, "citations": retrieved_chunks, "abstained": True}

    # 2. Contexto numerado [1], [2], ...
    context_parts = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[{idx}] Fuente: {chunk['source']} (título: {chunk.get('title', '')}, "
            f"chunk #{chunk['chunk_index']})\n{chunk['text']}"
        )
    context_block = "\n\n---\n\n".join(context_parts)

    prompt = (
        f"Fragmentos:\n{context_block}\n\n"
        f"Pregunta: {question}\n\n"
        "Respuesta (en español, con citas [n]):"
    )

    # 3. Llamada a Gemini (sin falso fallback: si falla, se ve el error)
    client = genai.Client(api_key=GOOGLE_API_KEY, http_options={"timeout": 30000})
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.1,
    )

    response = None
    last_exc: Exception | None = None
    for model_name in dict.fromkeys([GENERATION_MODEL]):
        for _ in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                break
            except Exception as exc:
                last_exc = exc
                log.exception("Gemini falló con el modelo %s", model_name)
                if "503" in str(exc) or "UNAVAILABLE" in str(exc):
                    time.sleep(2)
                    continue
                break
        if response is not None:
            break

    if response is None:
        raise RuntimeError(f"Gemini no disponible: {last_exc}")

    # 4. Extraer texto
    answer_text = (response.text or "").strip()
    abstained = _is_abstention(answer_text)
    if not answer_text:
        answer_text = ABSTAIN_MESSAGE

    return {
        "answer": answer_text,
        "citations": retrieved_chunks,
        "abstained": abstained,
    }
