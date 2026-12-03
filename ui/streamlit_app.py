"""Interfaz de usuario Streamlit para el sistema RAG de críticas de cine.
Se comunica exclusivamente con FastAPI mediante peticiones HTTP JSON.
"""

import os
import re

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="RAG Críticas de Cine — Muchocine",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Sistema RAG — Críticas de Cine (Muchocine)")
st.caption("Arquitectura: Streamlit → FastAPI → ChromaDB + Google AI (Embeddings & Gemini)")


def fetch_health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=4)
        if r.status_code == 200:
            return True, r.json()
        return False, {"detail": r.text}
    except requests.RequestException as exc:
        return False, {"detail": str(exc)}


def api_error_detail(resp: requests.Response) -> str:
    try:
        return resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text


with st.sidebar:
    st.header("Estado del sistema")
    api_ok, health_data = fetch_health()
    if api_ok:
        total_chunks = health_data.get("chromadb", {}).get("total_chunks", 0)
        st.success(f"API conectada ({API_URL})")
        st.metric("Chunks en ChromaDB", total_chunks)
    else:
        st.error("API FastAPI no accesible")
        st.info("Ejecuta: `py -m uvicorn app.main:app --reload --port 8000`")
        total_chunks = 0

    st.divider()
    st.header("1. Ingesta de documentos")

    if st.button("📂 Indexar corpus por defecto (data/)", use_container_width=True, disabled=not api_ok):
        with st.spinner("Generando embeddings con Google AI e indexando en ChromaDB..."):
            try:
                resp = requests.post(f"{API_URL}/ingest/folder", json={}, timeout=300)
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state["ingest_msg"] = (
                        f"Indexados {data['documents_indexed']} documentos "
                        f"({data['chunks_indexed']} chunks)."
                    )
                    st.rerun()
                else:
                    st.error(f"Error ({resp.status_code}): {api_error_detail(resp)}")
            except requests.RequestException as exc:
                st.error(f"Error de conexión: {exc}")

    uploaded_files = st.file_uploader(
        "O sube tus propias críticas (.md, .txt, .pdf)",
        type=["md", "txt", "pdf"],
        accept_multiple_files=True,
    )
    if st.button("⬆️ Subir e indexar archivos", use_container_width=True, disabled=not (api_ok and uploaded_files)):
        with st.spinner("Subiendo y vectorizando archivos..."):
            try:
                files_payload = [
                    ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                    for f in uploaded_files
                ]
                resp = requests.post(f"{API_URL}/ingest", files=files_payload, timeout=300)
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state["ingest_msg"] = (
                        f"Subidos {data['documents_indexed']} documentos "
                        f"({data['chunks_indexed']} chunks)."
                    )
                    st.rerun()
                else:
                    st.error(f"Error ({resp.status_code}): {api_error_detail(resp)}")
            except requests.RequestException as exc:
                st.error(f"Error de conexión: {exc}")

    if "ingest_msg" in st.session_state:
        st.success(st.session_state.pop("ingest_msg"))

    st.divider()
    st.header("Parámetros de búsqueda")
    top_k = st.slider("Top-K fragmentos", min_value=1, max_value=10, value=4)
    min_score = st.slider(
        "Umbral mínimo de similitud (abstención)",
        min_value=0.0, max_value=1.0, value=0.60, step=0.05,
    )
    source_filter = st.text_input("Filtrar por archivo (opcional)", placeholder="ej. muchocine_001.md")


if api_ok and total_chunks == 0:
    st.warning(
        "⚠️ El índice ChromaDB está vacío. Haz clic en **'Indexar corpus por defecto (data/)'** "
        "en la barra lateral antes de hacer preguntas."
    )

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("query_form", clear_on_submit=False):
    question = st.text_input(
        "Escribe tu pregunta sobre las críticas de cine:",
        placeholder="Ej: ¿Quién interpreta a Ellen Ripley en Alien?",
    )
    submitted = st.form_submit_button("🔍 Preguntar", disabled=not api_ok)

if submitted:
    if not question.strip():
        st.warning("Por favor, escribe una pregunta antes de enviar.")
    else:
        payload = {
            "question": question.strip(),
            "top_k": top_k,
            "min_score": min_score,
            "source": source_filter.strip() or None,
        }
        with st.spinner("Buscando evidencia en ChromaDB y generando respuesta con Gemini..."):
            try:
                resp = requests.post(f"{API_URL}/query", json=payload, timeout=90)
                if resp.status_code == 200:
                    st.session_state.history.insert(
                        0, {"question": question.strip(), "result": resp.json()}
                    )
                else:
                    st.error(f"Error de la API ({resp.status_code}): {api_error_detail(resp)}")
            except requests.RequestException as exc:
                st.error(f"No se pudo conectar con FastAPI: {exc}")

for idx, item in enumerate(st.session_state.history):
    q = item["question"]
    res = item["result"]
    st.markdown(f"### Pregunta: {q}")

    if res["abstained"]:
        st.warning(f"🛑 **Abstención:** {res['answer']}")
    else:
        st.info(res["answer"])

    citations = res.get("citations", [])
    if citations:
        # Números [n] realmente citados por Gemini en su respuesta
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", res["answer"])} if not res["abstained"] else set()

        label = (
            f"📚 Evidencia ({len(citations)} chunks recuperados"
            + (f", {len(cited)} citados)" if cited else ")")
        )
        with st.expander(label, expanded=(idx == 0)):
            for i, cit in enumerate(citations, start=1):
                mark = "✅ citado" if i in cited else "· recuperado"
                st.markdown(
                    f"**[{i}] `{cit['source']}`** — {cit.get('title', '')} | "
                    f"Chunk #{cit['chunk_index']} | "
                    f"**Score:** `{cit['score']:.4f}` | {mark}"
                )
                st.caption(cit["text"])
                st.divider()