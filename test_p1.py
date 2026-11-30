"""Tests de la Personne 1 : chunk.py et store.py, sans Google AI ni clé.

Usage (depuis rag-films/) :
    python test_p1.py ecrire     # indexe des chunks avec de faux vecteurs
    python test_p1.py lire       # (nouveau processus) vérifie que les données sont toujours là
"""
import os
import sys
import tempfile
from pathlib import Path

# Base de test séparée : on ne touche jamais au vrai dossier chroma/
os.environ["CHROMA_DIR"] = str(Path(tempfile.gettempdir()) / "chroma_test_p1")
os.environ["COLLECTION"] = "test"

sys.path.insert(0, ".")
from app.chunk import chunk_text  # noqa: E402
from app import store  # noqa: E402


def test_chunk():
    texte = " ".join(f"mot{i}" for i in range(600))
    c = chunk_text(texte, size=250, overlap=50)
    assert len(c) == 3, f"attendu 3 chunks, obtenu {len(c)}"
    # les 50 derniers mots du chunk 0 = les 50 premiers du chunk 1
    assert c[0].split()[-50:] == c[1].split()[:50], "recouvrement incorrect"
    assert len(c[0].split()) == 250
    assert chunk_text("") == [] and chunk_text("   \n ") == []
    assert len(chunk_text("un deux trois", 250, 50)) == 1
    for size, ov in [(0, 0), (10, 10), (10, 20)]:
        try:
            chunk_text("a b c", size, ov)
        except ValueError:
            pass
        else:
            raise AssertionError(f"ValueError attendue pour size={size}, overlap={ov}")
    print("chunk_text : OK")


# 3 faux vecteurs de dimension 4 : A et B sont proches, C est opposé
A = [1.0, 0.0, 0.0, 0.0]
B = [0.9, 0.1, 0.0, 0.0]
C = [0.0, 0.0, 1.0, 0.0]


def ecrire():
    n = store.add_chunks("film_a.md", "Film A", ["texte A1", "texte A2"], [A, B])
    n += store.add_chunks("film_c.md", "Film C", ["texte C1"], [C])
    assert n == 3 and store.count() == 3, store.count()
    # réindexer le même fichier ne doit PAS créer de doublons
    store.add_chunks("film_a.md", "Film A", ["texte A1", "texte A2"], [A, B])
    assert store.count() == 3, "doublons après réindexation"
    print("écriture : OK, chunks stockés =", store.count())


def lire():
    assert store.count() == 3, f"index perdu au redémarrage : {store.count()} chunks"
    hits = store.query([1.0, 0.05, 0.0, 0.0], top_k=2)
    assert hits[0]["source"] == "film_a.md", hits
    assert hits[0]["score"] > hits[1]["score"] or hits[1]["source"] == "film_a.md"
    assert set(hits[0]) == {"id", "source", "title", "chunk_index", "text", "score"}
    # filtre par source
    only_c = store.query(A, top_k=5, source="film_c.md")
    assert [h["source"] for h in only_c] == ["film_c.md"]
    # top_k plus grand que l'index : pas d'erreur
    assert len(store.query(A, top_k=50)) == 3
    assert store.list_sources() == ["film_a.md", "film_c.md"]
    store.delete_source("film_c.md")
    assert store.count() == 2
    print("lecture / persistance : OK")
    for h in store.query(A, 3):
        print("  ", h["source"], h["chunk_index"], "score", h["score"])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tout"
    if mode in ("tout", "chunk"):
        test_chunk()
    if mode == "ecrire":
        import shutil
        shutil.rmtree(os.environ["CHROMA_DIR"], ignore_errors=True)
        ecrire()
    if mode == "lire":
        lire()