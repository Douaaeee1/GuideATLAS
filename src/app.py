"""
app.py — ATLAS© RAG Chatbot — Streamlit UI (Premium Redesign)
White + ATLAS Red (#AB2328) palette. World-class visual quality.
"""

import sys
import os
from dotenv import load_dotenv

# Charger les variables d'environnement avant les imports qui en dépendent
load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from pathlib import Path

from src.config import LOGO_ATLAS, LOGO_PETIT
from src.retriever import is_indexed
from src.chatbot import generate_response
from src.prompts import GREETING_RESPONSES_FR

from src.logger import log_interaction

TEAM_IMAGE = Path(__file__).parent.parent / "assets" / "equipee.PNG"

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ATLAS© Assistant",
    page_icon=str(LOGO_PETIT) if LOGO_PETIT.exists() else "🔴",
    layout="centered",
)

# ─────────────────────────────────────────────────────────────────────────────
# DESIGN SYSTEM — Pure White + ATLAS Red
# ─────────────────────────────────────────────────────────────────────────────

def load_css():
    css_file = Path(__file__).parent / "styles.css"
    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.error("Styles file not found.")

load_css()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

UI_STRINGS = {
    "fr": {
        "title": "Assistant",
        "subtitle": "Logiciel actuariel — Assistance intelligente",
        "new_conv": "🗑  Nouvelle conversation",
        "nav_chat": "💬  Chatbot",
        "nav_help": "ℹ  Aide / À propos",
        "placeholder": "Posez votre question sur ATLAS©…",
        "searching": "Recherche dans la documentation…",
        "index_ok": "Index opérationnel",
        "index_warn": "⚠ Index absent — lancez ingest_atlas.py",
        "no_index_msg": (
            "⚠️ **Index non construit.**\n\n"
            "Exécutez d'abord :\n```\npython src/ingest_atlas.py\n```"
        ),
        "you": "VOUS",
        "bot": "ASSISTANT",
        "empty_headline": "Comment puis-je vous aider ?",
        "empty_sub": "Posez une question sur les fonctionnalités, modules, données ou méthodologie d'ATLAS©.",
        "suggestions": [
            "Quels sont les modules d'ATLAS ?",
            "Comment importer des données ?",
            "Quel est l’objectif du logiciel ATLAS ?",
        ],
    }
}


def render_message(role: str, content: str, sources: list | None, ui: dict):
    """Render one chat row: label + bubble + optional source pills."""
    css = "user" if role == "user" else "bot"

    label_html = (
        f'<div class="user-label">{ui["you"]}</div>'
        if role == "user"
        else f'<div class="bot-label">{ui["bot"]}</div>'
    )

    safe_content = (
        content.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )

    bubble_html = f'<div class="chat-bubble {css}">{safe_content}</div>'
    html = f'<div class="chat-row {css}">{label_html}{bubble_html}</div>'
    st.markdown(html, unsafe_allow_html=True)


def detect_greeting(text: str) -> str | None:
    normed = text.lower().strip().rstrip("!.?")
    return GREETING_RESPONSES_FR.get(normed)


def render_header(ui: dict):
    """Render the logo + title header."""
    st.markdown('<div style="margin-bottom: 2rem;">', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 4])
    with col1:
        if LOGO_ATLAS.exists():
            st.image(str(LOGO_ATLAS), width="stretch")
    with col2:
        st.markdown(
            f'<div class="atlas-title" style="margin-top: 5px;">{ui["title"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="atlas-subtitle">{ui["subtitle"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="creative-segment"></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


def render_team_section():
    st.markdown("### Équipe")
    st.markdown("Pour toute information concernant ATLAS©, vous pouvez prendre contact avec :")

    if TEAM_IMAGE.exists():
        col1, col2, col3 = st.columns([1, 8, 1])
        with col2:
            st.image(str(TEAM_IMAGE), use_container_width=True)
    else:
        st.warning(f"Image équipe introuvable : {TEAM_IMAGE}")

    st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
st.session_state.lang = "fr"
if "history" not in st.session_state:
    st.session_state.history = []
if "current_page" not in st.session_state:
    st.session_state.current_page = "chat"


ui = UI_STRINGS["fr"]


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    if LOGO_ATLAS.exists():
        st.image(str(LOGO_ATLAS), width="stretch")
    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)

    ui = UI_STRINGS["fr"]

    st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)

    current_page = st.session_state.current_page

    if st.button(
        ui["nav_chat"],
        key="btn_nav_chat",
        type="primary" if current_page == "chat" else "secondary",
        use_container_width=True,
    ):
        st.session_state.current_page = "chat"
        st.rerun()

    if st.button(
        ui["nav_help"],
        key="btn_nav_help",
        type="primary" if current_page == "help" else "secondary",
        use_container_width=True,
    ):
        st.session_state.current_page = "help"
        st.rerun()

    is_chat = current_page == "chat"

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    if is_chat:
        if st.button(ui["new_conv"], key="new_conv_btn", use_container_width=True):
            st.session_state.messages = []
            st.session_state.history = []
            st.rerun()

    st.markdown("""
    <div class="sidebar-footer">
        <div class="sidebar-footer-company">FINACTU Group</div>
        <div class="sidebar-footer-detail">
            ATLAS© — Logiciel actuariel<br>
            <a href="mailto:atlas@finactu.com">atlas@finactu.com</a>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: AIDE
# ─────────────────────────────────────────────────────────────────────────────

if st.session_state.current_page == "help":
    render_header(ui)

    st.markdown("""
### Objectif
Le **Chatbot ATLAS©** répond à vos questions sur le logiciel ATLAS© à partir
de sa documentation officielle — manuels, références techniques et supports de formation.

### Limites
- Basé uniquement sur la documentation chargée.
- Ne remplace pas une formation complète.
- Ne donne pas d'avis actuariel ou juridique.
    """)

    render_team_section()

    st.markdown("""
- **Éditeur**: FINACTU Group
- **Website:** [www.finactu.com](http://www.finactu.com)
- **LinkedIn:** Group FINACTU
- **Tel:** +212 5 22 22 55 08
- **Email:** [atlas@finactu.com](mailto:atlas@finactu.com)
    """)

    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: CHATBOT
# ─────────────────────────────────────────────────────────────────────────────

render_header(ui)

if not is_indexed():
    st.warning(ui["no_index_msg"])
    st.stop()

st.markdown('<div class="chat-feed">', unsafe_allow_html=True)

if not st.session_state.messages:
    chips = "".join(f'<span class="chip">{s}</span>' for s in ui["suggestions"])

    st.markdown(f"""
    <div class="empty-state">
        <div class="empty-headline">{ui["empty_headline"]}</div>
        <div class="empty-sub">{ui["empty_sub"]}</div>
        <div class="chips-row">{chips}</div>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        render_message(
            role=msg["role"],
            content=msg["content"],
            sources=msg.get("sources"),
            ui=ui,
        )

st.markdown('</div>', unsafe_allow_html=True)

question = st.chat_input(ui["placeholder"])

if question:
    q = question.strip()
    if not q:
        st.stop()

    st.session_state.messages.append({"role": "user", "content": q})

    greeting_reply = detect_greeting(q)
    if greeting_reply:
        st.session_state.messages.append(
            {"role": "assistant", "content": greeting_reply, "sources": []}
        )
        st.rerun()

    with st.spinner(ui["searching"]):
        result = generate_response(
            query=q,
            conversation_history=st.session_state.history,
            lang="fr",
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })

    log_interaction(
        question=q,
        chunks_used=result.get("chunks_used", 0),
    )

    st.session_state.history.append({"role": "user", "content": q})
    st.session_state.history.append({"role": "assistant", "content": result["answer"]})
    st.session_state.history = st.session_state.history[-20:]

    st.rerun()