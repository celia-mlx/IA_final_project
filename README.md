# Sistema RAG — Críticas de cine (Muchocine)

Sistema RAG (generación aumentada por recuperación) sobre un corpus de
60 fichas y críticas de cine en español. Responde con evidencia recuperada,
cita las fuentes con `[n]` y se abstiene si no hay evidencia.

## Arquitectura

```
Usuario
  └── Streamlit (puerto 8501)
        └── HTTP JSON
              └── FastAPI (puerto 8000)
                    ├── Google AI  → embeddings (gemini-embedding-001)
                    ├── ChromaDB   → persistencia y k-NN (similitud coseno)
                    └── Google AI  → generación (Gemini)
```

Streamlit es solo un cliente HTTP de FastAPI: nunca habla directamente
con ChromaDB ni con Google AI.

## Estructura

```
rag-app/
  README.md
  requirements.txt
  .env.example
  .gitignore
  pruebas                 #3 capturas de pantalla de respuestas
  download_muchocine.py   # genera el corpus en data/
  data/                   # 60 documentos .md
  chroma/                 # índice persistente (ignorado por git)
  app/
    main.py               # FastAPI: /health, /ingest, /ingest/folder, /query
    config.py             # parámetros (modelos, chunking, umbral)
    chunk.py              # partición en chunks con overlap
    embed.py              # embeddings con Google AI
    store.py              # ChromaDB: alta y consulta top-k
    generate.py           # Gemini: respuesta anclada + abstención
  ui/
    streamlit_app.py      # interfaz
```

## Instalación

1. Crear y activar el entorno virtual (Windows):

```
py -m venv venv
venv\Scripts\activate
```

2. Instalar dependencias:

```
py -m pip install -r requirements.txt
```

3. Obtener una clave en [Google AI Studio](https://aistudio.google.com/apikey)
   y crear el archivo `.env` a partir de `.env.example`:

```
GOOGLE_API_KEY=tu_clave_aqui
```

El archivo `.env` NO se sube al repositorio.

4. (Opcional) Regenerar el corpus:

```
py download_muchocine.py
```

## Ejecución

Terminal 1 — API:

```
py -m uvicorn app.main:app --reload --port 8000
```

Documentación interactiva: http://localhost:8000/docs

Terminal 2 — Interfaz (con el venv activado):

```
py -m streamlit run ui/streamlit_app.py
```

Abre http://localhost:8501.

## Uso

1. En la barra lateral, pulsar **Indexar corpus por defecto (data/)**
   (o subir archivos propios .md, .txt, .pdf).
2. Escribir una pregunta y pulsar **Preguntar**.
3. La interfaz muestra la respuesta, las citas `[n]` y los chunks usados
   (origen, posición y score).

Prueba por línea de comandos:

```
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"question\": \"¿Quién interpreta a Ellen Ripley en Alien?\", \"top_k\": 4}"
```

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado de la API y de ChromaDB |
| POST | `/ingest` | Sube archivos, los parte en chunks, los incrusta y los guarda |
| POST | `/ingest/folder` | Indexa una carpeta local (por defecto `data/`) |
| POST | `/query` | Pregunta → `answer`, `citations`, `abstained` |

## Decisiones de diseño

- **Chunking:** 250 palabras con 50 de solape. Cada ficha de película es
  corta (~100 palabras), por lo que normalmente un documento equivale a un
  chunk. Antes de incrustar se antepone el título al texto para mejorar
  la recuperación por nombre de película.
- **Embeddings:** `gemini-embedding-001`, el mismo modelo para documentos
  y preguntas. Se usa `task_type=RETRIEVAL_DOCUMENT` al indexar y
  `RETRIEVAL_QUERY` al consultar.
- **ChromaDB:** colección persistente en `chroma/`, distancia coseno.
  Los vectores se calculan con Google AI y se pasan con `embeddings=`
  (no se usa el embedder por defecto de Chroma).
- **Generación:** Gemini con instrucción de sistema que obliga a responder
  en español, solo con los fragmentos y con citas `[n]`.
- **Abstención (dos barreras):**
  1. Si el mejor score recuperado es menor que `min_score` (0.60 por
     defecto, ajustable en la UI), no se llama a Gemini y se responde con
     el mensaje de abstención.
  2. Si el score pasa el umbral pero los fragmentos no contienen la
     respuesta, Gemini debe responder exactamente el mensaje de abstención,
     y la API devuelve `abstained: true`.

## Qué hace cada pieza

- **Google AI (embeddings):** convierte chunks y preguntas en vectores.
- **Google AI (Gemini):** redacta la respuesta a partir de los chunks.
- **ChromaDB:** guarda chunks, vectores y metadatos, y devuelve los
  top-k más similares.
- **FastAPI:** orquesta ingesta, recuperación y generación.
- **Streamlit:** interfaz de usuario.

## Problemas frecuentes

- `ModuleNotFoundError: app`: ejecutar uvicorn desde la raíz del proyecto.
- Error 404 de Gemini: el modelo ya no existe; actualizar
  `GENERATION_MODEL` en `app/config.py`.
- Cambiar el modelo de embeddings obliga a borrar `chroma/` y reindexar.
