"""Chunk the regulations by article, embed via LangChain, and store in Chroma."""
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
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    chunks = build_chunks()
    print(f"Built {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    documents = [
        Document(page_content=c["text"],
                 metadata={"article": c["article"], "page": c["page"]},
                 id=c["id"])
        for c in chunks
    ]

    print("Embedding + storing via LangChain Chroma ...")
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
    # rebuild cleanly each run
    existing = store.get()
    if existing and existing.get("ids"):
        store.delete(ids=existing["ids"])
    store.add_documents(documents)

    print(f"Stored {store._collection.count()} chunks in ./{CHROMA_DIR}")
    return store


if __name__ == "__main__":
    store = build_store()
    hits = store.similarity_search("qualifying format", k=2)
    print("\nSample retrieval for 'qualifying format':")
    for d in hits:
        print(f"  [{d.metadata['article']} p.{d.metadata['page']}] {d.page_content[:80]}...")