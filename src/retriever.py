"""
Hybrid retrieval (dense + BM25) with cross-encoder reranking.

Dense (semantic) search catches paraphrased / intent questions; BM25 (keyword)
search catches exact tokens like "B3.4" that dense embeddings miss. The two
candidate lists are merged and reranked by a cross-encoder so the most relevant
chunk rises to the top.

The returned `score` is the best DENSE cosine similarity among the results.
Keeping the confidence signal on a stable 0-1 scale means the agent's
confidence-gate threshold stays meaningful — hybrid + rerank only changes
*which* chunks are selected, not the confidence signal.
"""
from __future__ import annotations
from functools import lru_cache

CHROMA_DIR = "chroma_db"
COLLECTION = "sporting_regs_2026"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DENSE_K = 8      # candidates from dense (semantic) search
BM25_K = 8       # candidates from BM25 (keyword) search
FINAL_K = 4      # chunks returned after reranking


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


@lru_cache(maxsize=1)
def _collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(COLLECTION)


@lru_cache(maxsize=1)
def _bm25():
    """Build a BM25 index over all stored chunks (built once, cached)."""
    from rank_bm25 import BM25Okapi
    data = _collection().get(include=["documents", "metadatas"])
    docs, metas = data["documents"], data["metadatas"]
    bm25 = BM25Okapi([d.lower().split() for d in docs])
    return bm25, docs, metas


def _dense_candidates(query: str):
    emb = _model().encode([query], normalize_embeddings=True).tolist()
    res = _collection().query(query_embeddings=emb, n_results=DENSE_K,
                              include=["metadatas", "documents", "distances"])
    return [{"article": md["article"], "page": md["page"], "text": doc,
             "dense_score": 1.0 - float(dist)}
            for md, doc, dist in zip(res["metadatas"][0], res["documents"][0], res["distances"][0])]


def _bm25_candidates(query: str):
    bm25, docs, metas = _bm25()
    scores = bm25.get_scores(query.lower().split())
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:BM25_K]
    return [{"article": metas[i]["article"], "page": metas[i]["page"],
             "text": docs[i], "dense_score": 0.0} for i in ranked]


def retrieve(query: str, k: int = FINAL_K) -> list[dict]:
    """
    Hybrid retrieve + rerank.
    Returns up to k chunks: {"article", "page", "text", "score"}, ordered by
    rerank relevance. `score` is the best dense cosine similarity (confidence).
    """
    dense = _dense_candidates(query)
    sparse = _bm25_candidates(query)

    # Merge, de-duplicating on text; keep the dense score where we have one.
    merged = {}
    for c in dense + sparse:
        key = c["text"]
        if key not in merged or c["dense_score"] > merged[key]["dense_score"]:
            merged[key] = c
    candidates = list(merged.values())

    # Rerank the merged pool with the cross-encoder.
    pairs = [[query, c["text"]] for c in candidates]
    rerank_scores = _reranker().predict(pairs)
    for c, rs in zip(candidates, rerank_scores):
        c["rerank_score"] = float(rs)
    candidates.sort(key=lambda c: c["rerank_score"], reverse=True)

    top = candidates[:k]
    best_dense = max((c["dense_score"] for c in top), default=0.0)
    return [{"article": c["article"], "page": c["page"],
             "text": c["text"], "score": best_dense} for c in top]