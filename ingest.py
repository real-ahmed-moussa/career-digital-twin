"""
ingest.py
RAG ingestion pipeline for the personal career chatbot.
Loads all documents from the /me directory, chunks them,
embeds them using OpenAI, and stores them in a ChromaDB
in-memory collection.

Supported file types: .pdf, .txt, .md
Folder structure expected:
    me/
    ├── linkedin.pdf
    ├── cv.pdf
    ├── summary.txt
    ├── papers/     (PDFs and text)
    ├── projects/   (text files)
    └── blog/       (text files)
"""

import os
from pathlib import Path
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# ── Configuration ────────────────────────────────────────────────────────────

ME_DIR          = Path("me")
EMBED_MODEL     = "text-embedding-3-small"
COLLECTION_NAME = "personal_knowledge"
CHUNK_SIZE      = 500       # characters (≈ 125 tokens)
CHUNK_OVERLAP   = 100       # characters overlap between chunks

# ── Helpers ──────────────────────────────────────────────────────────────────

def extract_text_from_pdf(path: Path) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(str(path))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()


def extract_text_from_file(path: Path) -> str:
    """Extract text from .txt or .md files."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def load_documents(me_dir: Path) -> list[dict]:
    """
    Walk the me/ directory recursively and load all supported files.
    Returns a list of dicts: {"source": str, "text": str}
    """
    docs = []
    supported = {".pdf", ".txt", ".md"}

    for path in sorted(me_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            try:
                if path.suffix.lower() == ".pdf":
                    text = extract_text_from_pdf(path)
                else:
                    text = extract_text_from_file(path)

                if text:
                    docs.append({
                        "source": str(path.relative_to(me_dir)),
                        "text": text
                    })
                    print(f"  ✓ Loaded: {path.relative_to(me_dir)} "
                          f"({len(text):,} chars)")
                else:
                    print(f"  ⚠ Empty:  {path.relative_to(me_dir)}")

            except Exception as e:
                print(f"  ✗ Failed: {path.relative_to(me_dir)} — {e}")

    return docs


def chunk_text(text: str, source: str,
               chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split text into overlapping character-level chunks.
    Returns list of dicts: {"text": str, "source": str, "chunk_index": int}
    """
    chunks = []
    start = 0
    idx = 0

    while start < len(text):
        end = start + chunk_size

        # Try to break at a sentence boundary (. ! ?) within the last 100 chars
        if end < len(text):
            boundary = text.rfind(".", start + chunk_size - 100, end)
            if boundary == -1:
                boundary = text.rfind("\n", start + chunk_size - 100, end)
            if boundary != -1:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append({
                "text": chunk,
                "source": source,
                "chunk_index": idx
            })
        start = end - overlap
        idx += 1

    return chunks


def build_vector_store(openai_client: OpenAI) -> tuple[chromadb.Collection, chromadb.ClientAPI]:
    """
    Full ingestion pipeline:
      1. Load documents from me/
      2. Chunk each document
      3. Embed all chunks via OpenAI
      4. Store in ChromaDB in-memory collection
    Returns the ChromaDB collection ready for querying.
    """
    print("\n🔍 Loading documents from me/ ...")
    docs = load_documents(ME_DIR)

    if not docs:
        raise ValueError(
            f"No documents found in '{ME_DIR}'. "
            "Please add files to the me/ directory."
        )

    print(f"\n✂️  Chunking {len(docs)} document(s) ...")
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"], doc["source"])
        all_chunks.extend(chunks)
        print(f"  → {doc['source']}: {len(chunks)} chunks")

    print(f"\n📊 Total chunks to embed: {len(all_chunks)}")

    # ── Embed in batches (OpenAI max = 2048 per request) ─────────────────────
    print(f"\n🧠 Embedding chunks with {EMBED_MODEL} ...")
    BATCH_SIZE = 500
    all_embeddings = []

    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch = all_chunks[i : i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        response = openai_client.embeddings.create(
            model=EMBED_MODEL,
            input=texts
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)
        print(f"  Embedded batch {i // BATCH_SIZE + 1} "
              f"({min(i + BATCH_SIZE, len(all_chunks))}/{len(all_chunks)})")

    # ── Build ChromaDB in-memory collection ──────────────────────────────────
    print("\n💾 Storing in ChromaDB (in-memory) ...")
    chroma_client = chromadb.EphemeralClient()

    # Drop existing collection if rebuilding
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Add in batches (ChromaDB recommends < 5000 per call)
    for i in range(0, len(all_chunks), BATCH_SIZE):
        batch_chunks = all_chunks[i : i + BATCH_SIZE]
        batch_embeds = all_embeddings[i : i + BATCH_SIZE]

        collection.add(
            ids=[f"{c['source']}__chunk{c['chunk_index']}" for c in batch_chunks],
            embeddings=batch_embeds,
            documents=[c["text"] for c in batch_chunks],
            metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]}
                       for c in batch_chunks]
        )

    print(f"\n✅ Vector store ready — {collection.count()} chunks indexed.\n")
    return collection, chroma_client


def query_vector_store(query: str,
                       collection: chromadb.Collection,
                       openai_client: OpenAI,
                       top_k: int = 5) -> list[dict]:
    """
    Embed a query and retrieve the top_k most relevant chunks.
    Returns list of dicts: {"text": str, "source": str, "distance": float}
    """
    response = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=[query]
    )
    query_embedding = response.data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "distance": round(dist, 4)
        })

    return chunks
