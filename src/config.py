import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "docs"
CHROMA_PATH = DATA_DIR / "chroma_db"
BM25_PATH = DATA_DIR / "bm25_index.pkl"
ASSETS_DIR = BASE_DIR / "assets"

# Logos
LOGO_ATLAS = ASSETS_DIR / "logo_ATLAS.jpg"
LOGO_FINACTU = ASSETS_DIR / "logo_FINACTU.jpg"
LOGO_PETIT = ASSETS_DIR / "petit_logo.jpg"

# OpenAI Models
LLM_MODEL = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-large"
CONTEXT_MODEL = "gpt-4o-mini"

# RAG Parameters
CHUNK_SIZE = 1200    # Larger = fewer splits mid-procedure
CHUNK_OVERLAP = 200  # More overlap = fewer missed context boundaries
TOP_K = 25           # More candidates fed to GPT-4o

# API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Create directories if they don't exist
CHROMA_PATH.parent.mkdir(parents=True, exist_ok=True)
