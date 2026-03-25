"""
retriever.py — Hybrid RAG retrieval with Reciprocal Rank Fusion

Combines:
  - Semantic search via ChromaDB (text-embedding-3-large)
  - Keyword search via BM25 (rank_bm25)
  - Fused with Reciprocal Rank Fusion (RRF)

Usage:
    from src.retriever import retrieve
    chunks = retrieve("Quels sont les modules de retraite dans ATLAS ?", top_k=20)
"""

import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from src.config import CHROMA_PATH, BM25_PATH, EMBEDDING_MODEL, TOP_K

# ─────────────────────────────────────────────────────────────────────────────
# SINGLETON — load indexes once at module import
# ─────────────────────────────────────────────────────────────────────────────

_chroma_collection = None
_bm25 = None
_bm25_chunks = None


def _load_indexes():
    global _chroma_collection, _bm25, _bm25_chunks

    # ChromaDB
    if _chroma_collection is None:
        if not CHROMA_PATH.exists():
            raise FileNotFoundError(
                f"ChromaDB not found at {CHROMA_PATH}. Run: python src/ingest_atlas.py"
            )

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY introuvable")

        embedding_fn = OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name=EMBEDDING_MODEL,
        )
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _chroma_collection = client.get_collection(
            name="atlas_docs",
            embedding_function=embedding_fn,
        )

    # BM25
    if _bm25 is None:
        if not BM25_PATH.exists():
            raise FileNotFoundError(
                f"BM25 index not found at {BM25_PATH}. Run: python src/ingest_atlas.py"
            )
        with open(BM25_PATH, "rb") as f:
            payload = pickle.load(f)
        _bm25 = payload["bm25"]
        _bm25_chunks = payload["chunks"]


# ─────────────────────────────────────────────────────────────────────────────
# SEMANTIC SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def _semantic_search(query: str, n_results: int = 150) -> list[dict]:
    """Run embedding similarity search in ChromaDB. Returns ranked list of chunks."""
    results = _chroma_collection.query(
        query_texts=[query],
        n_results=min(n_results, _chroma_collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for doc, meta, dist in zip(docs, metas, dists):
        chunks.append({
            "chunk_id": meta.get("chunk_id", ""),
            "text": meta.get("original_text", doc),
            "contextualized_text": doc,
            "source": meta.get("source", ""),
            "page": meta.get("page", "?"),
            "doc_type": meta.get("doc_type", ""),
            "semantic_score": 1 - dist,  # cosine similarity
        })
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# BM25 SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def _bm25_search(query: str, n_results: int = 150) -> list[dict]:
    """Run BM25 keyword search. Returns top-n chunks sorted by BM25 score."""
    tokenized_query = query.lower().split()
    scores = _bm25.get_scores(tokenized_query)

    # Pair (index, score) and sort descending
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:n_results]

    chunks = []
    for idx, score in ranked:
        c = _bm25_chunks[idx]
        chunks.append({
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "contextualized_text": c.get("contextualized_text", c["text"]),
            "source": c["source"],
            "page": c["page"],
            "doc_type": c["doc_type"],
            "bm25_score": float(score),
        })
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# RECIPROCAL RANK FUSION
# ─────────────────────────────────────────────────────────────────────────────

def _rrf_fuse(semantic_list: list[dict], bm25_list: list[dict], k: int = 60) -> list[dict]:
    """
    Merge two ranked lists with Reciprocal Rank Fusion.
    score(chunk) = Σ 1 / (rank + k)
    """
    scores: dict[str, float] = {}
    meta_map: dict[str, dict] = {}

    for rank, chunk in enumerate(semantic_list):
        cid = chunk["chunk_id"] or chunk["text"][:40]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rank + k)
        meta_map[cid] = chunk

    for rank, chunk in enumerate(bm25_list):
        cid = chunk["chunk_id"] or chunk["text"][:40]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rank + k)
        if cid not in meta_map:
            meta_map[cid] = chunk

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    fused = []
    for cid, rrf_score in ranked:
        item = meta_map[cid].copy()
        item["rrf_score"] = rrf_score
        fused.append(item)
    return fused


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Hybrid retrieval: semantic + BM25 → RRF fusion → top_k results.

    Returns list of dicts with keys:
        text, source, page, doc_type, rrf_score
    """
    _load_indexes()

    n = 200  # Candidates per method before fusion (was 150)
    semantic = _semantic_search(query, n_results=n)
    bm25 = _bm25_search(query, n_results=n)
    fused = _rrf_fuse(semantic, bm25)
    return fused[:top_k]


def is_indexed() -> bool:
    """Return True if both ChromaDB and BM25 indexes exist."""
    return CHROMA_PATH.exists() and BM25_PATH.exists()