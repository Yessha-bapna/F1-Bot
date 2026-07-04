"""retriever.py — search wrapper around the Chroma store."""
from __future__ import annotations
from functools import lru_cache

CHROMA_DIR = "chroma_db"
COLLECTION = "sporting_regs_2026"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(COLLECTION)


def retrieve(query: str, k: int = 4) -> list[dict]:
    """
    Return up to k chunks, each:
      {"article": str, "page": int, "text": str, "score": float}
    where score is cosine similarity in [0, 1] (higher = closer).
    Results sorted best-first.
    """
    emb = _model().encode([query], normalize_embeddings=True).tolist()
    res = _collection().query(
        query_embeddings=emb,
        n_results=k,
        include=["metadatas", "documents", "distances"],
    )
    out = []
    for md, doc, dist in zip(res["metadatas"][0], res["documents"][0], res["distances"][0]):
        out.append({
            "article": md["article"],
            "page": md["page"],
            "text": doc,
            "score": 1.0 - float(dist),
        })
    return out