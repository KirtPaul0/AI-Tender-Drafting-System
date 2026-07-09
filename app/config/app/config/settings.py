"""
Application configuration for the AI Tender Drafting System.
"""

from pathlib import Path


class Settings:
    """
    Central configuration class.
    """

    # -----------------------------
    # Project directories
    # -----------------------------

    PROJECT_ROOT = Path.cwd()

    DATA_DIR = PROJECT_ROOT / "data"

    UPLOAD_DIR = DATA_DIR / "uploads"

    VECTOR_DB_DIR = DATA_DIR / "vector_db"

    GENERATED_DIR = DATA_DIR / "generated"

    LOG_DIR = PROJECT_ROOT / "logs"

    # -----------------------------
    # Embedding Model
    # -----------------------------

    EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

    # -----------------------------
    # Chunking
    # -----------------------------

    CHUNK_SIZE = 800

    CHUNK_OVERLAP = 150

    # -----------------------------
    # Vector Database
    # -----------------------------

    COLLECTION_NAME = "tender_documents"

    # -----------------------------
    # Supported document formats
    # -----------------------------

    SUPPORTED_EXTENSIONS = [
        ".pdf",
        ".docx",
        ".txt"
    ]