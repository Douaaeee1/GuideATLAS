"""
chatbot.py — Boucle RAG ATLAS© (CLI)

Orchestre la recherche documentaire + la génération gpt-4o avec historique multi-tour.
Exécution directe :
    python src/chatbot.py

Ou importer generate_response() pour l’utiliser dans app.py.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI

from src.config import LLM_MODEL, OPENAI_API_KEY
from src.retriever import retrieve, is_indexed
from src.prompts import (
    SYSTEM_PROMPT,
    USER_MESSAGE_TEMPLATE,
    FALLBACK_FR,
)


def get_client() -> OpenAI:
    """Crée le client OpenAI au moment de l'appel, pas au chargement du module."""
    api_key = os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY
    if not api_key:
        raise ValueError("OPENAI_API_KEY introuvable")
    return OpenAI(api_key=api_key)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTRUCTION DU CONTEXTE
# ─────────────────────────────────────────────────────────────────────────────

def build_context(chunks: list[dict]) -> str:
    """Formate les extraits récupérés dans un bloc de contexte."""
    parts = []
    for c in chunks:
        text = c.get("text", "")
        parts.append(text)
    return "\n\n---\n\n".join(parts)


def build_user_message(query: str, chunks: list[dict], lang: str = "fr") -> str:
    """Construit le message utilisateur final avec contexte + question."""
    context = build_context(chunks)
    return USER_MESSAGE_TEMPLATE.format(context=context, question=query)


# ─────────────────────────────────────────────────────────────────────────────
# GÉNÉRATION PRINCIPALE
# ─────────────────────────────────────────────────────────────────────────────

def generate_response(
    query: str,
    conversation_history: list[dict] | None = None,
    lang: str = "fr",
    top_k: int = 20,
) -> dict:
    """
    Récupère les extraits pertinents puis appelle gpt-4o pour générer une réponse.

    Args:
        query: Question de l'utilisateur.
        conversation_history: Messages précédents (dict role/content).
        lang: conservé pour compatibilité, mais le chatbot répond uniquement en français.
        top_k: Nombre d'extraits à récupérer.

    Returns:
        {
          "answer": str,
          "sources": [{"source": str, "page": str, "doc_type": str}, ...],
          "chunks_used": int,
        }
    """
    if conversation_history is None:
        conversation_history = []

    # Recherche documentaire
    chunks = retrieve(query, top_k=top_k)

    if not chunks:
        return {
            "answer": FALLBACK_FR,
            "sources": [],
            "chunks_used": 0,
        }

    # Construction des messages
    user_message = build_user_message(query, chunks, lang="fr")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *conversation_history,
        {"role": "user", "content": user_message},
    ]

    # Création du client au moment de l'appel
    client = get_client()

    # Appel gpt-4o
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.2,
    )
    answer = response.choices[0].message.content.strip()

    # Suppression des doublons dans les sources
    seen = set()
    sources = []
    for c in chunks:
        key = (c.get("source", ""), c.get("page", ""))
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": c.get("source", ""),
                "page": c.get("page", "?"),
                "doc_type": c.get("doc_type", ""),
            })

    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(chunks),
    }


# ─────────────────────────────────────────────────────────────────────────────
# BOUCLE CLI
# ─────────────────────────────────────────────────────────────────────────────

def cli_loop():
    if not is_indexed():
        print("❌  Aucun index trouvé. Veuillez exécuter : python src/ingest_atlas.py")
        sys.exit(1)

    print("=" * 60)
    print("  ATLAS© Assistant (RAG personnalisé — CLI)")
    print("  Tapez 'exit', 'quit' ou 'quitter' pour arrêter.")
    print("=" * 60)

    history: list[dict] = []

    while True:
        try:
            query = input("\n🧑 Vous : ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "quitter"):
            print("Au revoir !")
            break

        result = generate_response(query, conversation_history=history, lang="fr")

        print(f"\n🤖 ATLAS Assistant :\n{result['answer']}")

        if result["sources"]:
            print("\n📄 Sources :")
            for s in result["sources"][:5]:
                print(f"  • {s['source']}  (p. {s['page']})")

        # Ajout à l'historique (on garde les 10 derniers échanges)
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": result["answer"]})
        history = history[-20:]


if __name__ == "__main__":
    cli_loop()