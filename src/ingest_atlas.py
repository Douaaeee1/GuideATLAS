"""
ingest_atlas.py — ATLAS© Custom RAG Ingestion Pipeline (Option B)

Run once to index all documents in data/docs/:
    python src/ingest_atlas.py

Steps:
  1. Load documents (PDF, DOCX, PPTX, XLSX)
  2. Split into overlapping chunks
  3. Contextualize each chunk with GPT-4o-mini (Anthropic-style Contextual Retrieval)
  4. Embed with text-embedding-3-large
  5. Store in ChromaDB (persistent)
  6. Build a parallel BM25 index and save to disk
"""

import sys
import os
import pickle
import time

# Handle path resolution whether run from root or src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from openai import OpenAI
from rank_bm25 import BM25Okapi
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredWordDocumentLoader,
    TextLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    DOCS_DIR, CHROMA_PATH, BM25_PATH,
    EMBEDDING_MODEL, CONTEXT_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    OPENAI_API_KEY,
)
from src.prompts import CONTEXT_PROMPT

# ── OpenAI client ──────────────────────────────────────────────────────────────
client = OpenAI(api_key=OPENAI_API_KEY)


# ─────────────────────────────────────────────────────────────────────────────
# 1. DOCUMENT LOADING
# ─────────────────────────────────────────────────────────────────────────────

SUPPORTED = {
    ".pdf":  lambda p: PyPDFLoader(str(p)),
    ".docx": lambda p: UnstructuredWordDocumentLoader(str(p), mode="elements"),
    ".txt":  lambda p: TextLoader(str(p), encoding="utf-8"),
    ".pptx": lambda p: UnstructuredPowerPointLoader(str(p)),
    ".xlsx": lambda p: UnstructuredExcelLoader(str(p)),
}


def load_documents(docs_dir: Path) -> list[dict]:
    """
    Load all supported documents from docs_dir.
    Returns a list of dicts: {text, source, page, doc_type}
    """
    raw_docs = []
    files = [f for f in docs_dir.iterdir() if f.suffix.lower() in SUPPORTED]
    print(f"\n📂  Found {len(files)} document(s) in {docs_dir}")

    for file in files:
        ext = file.suffix.lower()
        loader_fn = SUPPORTED[ext]
        print(f"  → Loading: {file.name}")
        try:
            loader = loader_fn(file)
            pages = loader.load()
            for page in pages:
                raw_docs.append({
                    "text": page.page_content,
                    "source": file.name,
                    "page": page.metadata.get("page", 0),
                    "doc_type": infer_doc_type(file.name),
                })
        except Exception as e:
            print(f"  ⚠  Could not load {file.name}: {e}")

    print(f"\n✅  Loaded {len(raw_docs)} pages total.")
    return raw_docs


def infer_doc_type(filename: str) -> str:
    """Guess document type from filename keywords."""
    name = filename.lower()
    if "manuel" in name and "utilisateur" in name:
        return "user_manual"
    if "manuel" in name and ("référence" in name or "reference" in name):
        return "reference_manual"
    if "fonctionnalit" in name or "feature" in name:
        return "release_notes"
    if "input" in name or "output" in name:
        return "data_template"
    if any(k in name for k in ["formation", "training", "pilotage", "atelier"]):
        return "training"
    if any(k in name for k in ["methodolog", "actuari"]):
        return "methodology"
    return "general"


# ─────────────────────────────────────────────────────────────────────────────
# 2. CHUNKING
# ─────────────────────────────────────────────────────────────────────────────

def chunk_documents(raw_docs: list[dict]) -> list[dict]:
    """Split each page into overlapping token chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    # Use a global ID to avoid collisions with mode="elements" duplicated page numbers
    global_idx = 0
    for doc in raw_docs:
        text = doc["text"].strip()
        if not text:
            continue
        splits = splitter.split_text(text)
        for split in splits:
            chunks.append({
                "text": split,
                "source": doc["source"],
                "page": doc["page"],
                "doc_type": doc["doc_type"],
                "chunk_id": f"chunk_{global_idx}",
            })
            global_idx += 1
    print(f"✂   Created {len(chunks)} chunks.")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 3. CONTEXTUAL RETRIEVAL (Anthropic-style)
# ─────────────────────────────────────────────────────────────────────────────

def get_full_doc_text(source: str, raw_docs: list[dict]) -> str:
    """Get the full concatenated text for a given source document."""
    pages = [d["text"] for d in raw_docs if d["source"] == source]
    return "\n\n".join(pages)[:12000]  # Truncate to ~4K tokens for gpt-4o-mini


_full_doc_cache: dict[str, str] = {}


def contextualize_chunk(chunk: dict, raw_docs: list[dict]) -> str:
    """
    Call GPT-4o-mini to generate a 2–3 sentence context header for a chunk.
    Returns: '<context>\\n<original chunk text>'
    """
    source = chunk["source"]
    if source not in _full_doc_cache:
        _full_doc_cache[source] = get_full_doc_text(source, raw_docs)

    full_doc = _full_doc_cache[source]
    prompt = CONTEXT_PROMPT.format(
        full_document=full_doc,
        chunk_content=chunk["text"]
    )

    try:
        resp = client.chat.completions.create(
            model=CONTEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
        )
        context_header = resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  ⚠  Contextualization failed for {chunk['chunk_id']}: {e}")
        context_header = ""

    if context_header:
        return f"{context_header}\n\n{chunk['text']}"
    return chunk["text"]


def contextualize_all_chunks(chunks: list[dict], raw_docs: list[dict]) -> list[dict]:
    """Add a GPT-generated context prefix to each chunk."""
    print(f"\n🧠  Contextualizing {len(chunks)} chunks with {CONTEXT_MODEL}…")
    for i, chunk in enumerate(chunks):
        chunk["contextualized_text"] = contextualize_chunk(chunk, raw_docs)
        if (i + 1) % 20 == 0:
            print(f"  … {i + 1}/{len(chunks)} done")
        time.sleep(0.05)  # Gentle rate-limit buffer
    print(f"✅  Contextualization complete.")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 4. EMBED + INDEX IN CHROMADB
# ─────────────────────────────────────────────────────────────────────────────

def build_chroma_index(chunks: list[dict]) -> None:
    """Embed contextualized chunks and store in a persistent ChromaDB collection."""
    print(f"\n📦  Building ChromaDB index at {CHROMA_PATH}…")
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    embedding_fn = OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        model_name=EMBEDDING_MODEL
    )

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Delete existing collection to avoid stale data
    try:
        chroma_client.delete_collection("atlas_docs")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name="atlas_docs",
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    # Batch upsert (ChromaDB limit: 5461 per batch)
    BATCH = 100
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start: start + BATCH]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["contextualized_text"] for c in batch],
            metadatas=[
                {
                    "source": c["source"],
                    "page": str(c["page"]),
                    "doc_type": c["doc_type"],
                    "original_text": c["text"][:1000],  # stored for display
                }
                for c in batch
            ],
        )
        print(f"  → Indexed batch {start // BATCH + 1} ({len(batch)} chunks)")

    print(f"✅  ChromaDB index complete ({len(chunks)} chunks).")


# ─────────────────────────────────────────────────────────────────────────────
# 5. BUILD BM25 INDEX
# ─────────────────────────────────────────────────────────────────────────────

def build_bm25_index(chunks: list[dict]) -> None:
    """Tokenize chunks and build a BM25 index, then save to disk."""
    print(f"\n🔍  Building BM25 index → {BM25_PATH}…")
    tokenized = [c["contextualized_text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)

    # Save both the BM25 object and the chunk metadata (for retrieval)
    payload = {
        "bm25": bm25,
        "chunks": [
            {
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "contextualized_text": c["contextualized_text"],
                "source": c["source"],
                "page": c["page"],
                "doc_type": c["doc_type"],
            }
            for c in chunks
        ],
    }
    BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(payload, f)

    print(f"✅  BM25 index saved ({len(chunks)} entries).")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ATLAS© Custom RAG Ingestion Pipeline")
    print("=" * 60)

    # 1. Load
    raw_docs = load_documents(DOCS_DIR)
    if not raw_docs:
        print("❌  No documents found in data/docs/. Aborting.")
        sys.exit(1)

    # 2. Chunk
    chunks = chunk_documents(raw_docs)

    # 3. Contextualize
    chunks = contextualize_all_chunks(chunks, raw_docs)

    # 4. Embed → ChromaDB
    build_chroma_index(chunks)

    # 5. BM25
    build_bm25_index(chunks)

    print("\n🎉  Ingestion complete! You can now launch the chatbot:")
    print("     streamlit run src/app.py\n")


if __name__ == "__main__":
    main()
