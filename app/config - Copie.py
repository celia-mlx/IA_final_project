import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = str((BASE_DIR / "chroma").resolve())
DATA_DIR = str((BASE_DIR / "data").resolve())
COLLECTION_NAME = "muchocine_rag"

CHUNK_WORDS = 250
CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 4
MIN_SCORE = 0.60

ABSTAIN_MESSAGE = "No tengo evidencia suficiente en el corpus para responder."
