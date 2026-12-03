# Reporte — Sistema RAG de críticas de cine (Muchocine)

## 1. Dominio y corpus
Dominio: fichas técnicas y críticas de 60 películas en español (estilo
Muchocine). Corpus: 60 documentos Markdown (unas 6 000 palabras en total),
60 chunks indexados. Modelo de embeddings: `gemini-embedding-001`.
Modelo de generación: Gemini (`gemini-3.5-flash-lite`).

## 2. Partición
Chunks de 250 palabras con 50 de solape. Cada ficha tiene unas 100
palabras, así que un documento equivale a un chunk. Se eligió ese tamaño
porque permite críticas más largas sin cortar ideas a la mitad, y el
solape evita perder contexto en los límites. Antes de incrustar se
antepone el título al texto para mejorar la recuperación por nombre de
película.

## 3. Abstención
Dos barreras:
1. Si el mejor score coseno es menor que `min_score` (0.60 por defecto,
   ajustable en la UI), no se llama a Gemini y se responde con el mensaje
   de abstención.
2. Si el score supera el umbral pero los fragmentos no contienen la
   respuesta, la instrucción de sistema obliga a Gemini a responder
   exactamente el mensaje de abstención; la API devuelve `abstained: true`.

Resultados observados:
- "¿Quién interpreta a Ellen Ripley en Alien?": score 0.7245, respuesta
  correcta con cita [1].
- "¿Qué película habla de la eutanasia?": score 0.6637, respuesta correcta
  (Mar Adentro) con cita [1].
- "¿De qué trata Titanic?": score 0.6080 (supera el umbral), Gemini se
  abstiene (barrera 2).
- "¿Cómo se hace una tarta de manzana?": score 0.5615, abstención por
  umbral (barrera 1).

## 4. Qué hace cada pieza
- Google AI (embeddings): convierte chunks y preguntas en vectores, con
  `RETRIEVAL_DOCUMENT` al indexar y `RETRIEVAL_QUERY` al consultar.
- Google AI (Gemini): redacta la respuesta en español usando solo los
  chunks recuperados, con citas [n].
- ChromaDB: guarda chunks, vectores y metadatos de forma persistente
  (distancia coseno) y devuelve los top-k más similares.
- FastAPI orquesta el flujo y Streamlit es solo el cliente HTTP.
