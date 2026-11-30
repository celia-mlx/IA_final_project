from __future__ import annotations

"""
Cette fonction : 
- découpe le texte en mots avec split() ;*
- avance par pas de size − overlap (ici 200) 
- à chaque pas, prend size mots et les recolle en un morceau 
- s'arrête quand la fenêtre atteint la fin du texte
"""

def chunk_text(text: str, size: int = 250, overlap: int = 50) -> list[str]:
    """Découpe `text` en fenêtres de `size` mots, avec `overlap` mots communs."""
    if size <= 0:
        raise ValueError("size doit être > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap doit être dans [0, size)")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        chunks.append(" ".join(window))
        if start + size >= len(words):
            break
    return chunks
