"""Chunk the regulations by article, embed locally, and store in Chroma."""
from __future__ import annotations
import re
from src.load import download_if_missing, load_pages

CHROMA_DIR = "chroma_db"
COLLECTION = "sporting_regs_2026"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

ARTICLE_RE = re.compile(r"^(B\d+(?:\.\d+){0,3})\b")
MAX_CHARS = 1400


def _iter_article_blocks(pages):
    """Yield (article_id, page, text) blocks, split on article-number lines."""
    current_id = "B0"
    current_page = pages[0]["page"]
    buf = []
    for pg in pages:
        for line in pg["text"].split("\n"):
            m = ARTICLE_RE.match(line.strip())
            if m:
                if buf:
                    yield current_id, current_page, "\n".join(buf).strip()
                current_id = m.group(1)
                current_page = pg["page"]
                buf = [line.strip()]
            else:
                buf.append(line.strip())
    if buf:
        yield current_id, current_page, "\n".join(buf).strip()


def _split_large(text):
    """Split an over-long block into <= MAX_CHARS pieces on newline boundaries."""
    if len(text) <= MAX_CHARS:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = start + MAX_CHARS
        nl = text.rfind("\n", start, end)
        if nl > start + MAX_CHARS // 2:
            end = nl
        pieces.append(text[start:end].strip())
        start = end
    return [p for p in pieces if p]


def build_chunks():
    download_if_missing()
    pages = load_pages()
    chunks, n = [], 0
    for art_id, page, block in _iter_article_blocks(pages):
        if not block:
            continue
        for piece in _split_large(block):
            chunks.append({"id": f"chunk-{n:04d}", "article": art_id,
                           "page": page, "text": piece})
            n += 1
    return chunks


def build_store():
    import chromadb
    from sentence_transformers import SentenceTransformer
    chunks = build_chunks()
    print(f"Built {len(chunks)} chunks.")
    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    print("Embedding locally ...")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True,
                              normalize_embeddings=True).tolist()
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    coll = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    coll.add(ids=[c["id"] for c in chunks], documents=texts, embeddings=embeddings,
             metadatas=[{"article": c["article"], "page": c["page"]} for c in chunks])
    print(f"Stored {coll.count()} chunks in ./{CHROMA_DIR}")
    return coll


if __name__ == "__main__":
    coll = build_store()
    sample = coll.get(limit=2, include=["metadatas", "documents"])
    print("\nSample chunks:")
    for md, doc in zip(sample["metadatas"], sample["documents"]):
        print(f"  [{md['article']} p.{md['page']}] {doc[:90]}...")