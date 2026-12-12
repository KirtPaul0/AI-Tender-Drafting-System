"""
Knowledge Base Indexer
======================

Loads GCC, Procurement Manual, and Template documents from `KNOWLEDGE_DIR`,
splits them into metadata-enriched chunks, and indexes them into ChromaDB.
"""

from typing import Any, Dict, Optional

from app.config.settings import settings
from app.ingestion.pdf_loader import PDFLoader
from app.preprocessing.text_chunker import TextChunker
from app.utils.logger import get_logger
from app.vectordb.chroma_db import ChromaVectorDB

logger = get_logger(__name__)


def ensure_knowledge_indexed(
    vector_db: Optional[ChromaVectorDB] = None,
    force_reindex: bool = False,
) -> Dict[str, Any]:
    """
    Ensure the knowledge base is indexed in ChromaDB.
    Skips re-indexing if chunks already exist unless `force_reindex=True`.
    """
    db = vector_db or ChromaVectorDB()
    existing_count = db.count()

    if existing_count > 0 and not force_reindex:
        logger.info(f"Knowledge base already indexed ({existing_count} chunks).")
        return db.get_collection_stats()

    if force_reindex and existing_count > 0:
        db.clear()

    logger.info(f"Loading knowledge documents from '{settings.KNOWLEDGE_DIR}'...")
    loader = PDFLoader(settings.KNOWLEDGE_DIR)
    pages = loader.load_documents()
    if not pages:
        raise RuntimeError(
            f"No PDF documents found in '{settings.KNOWLEDGE_DIR}'."
        )

    chunker = TextChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    chunks = chunker.split_documents(pages)
    db.add_chunks(chunks)

    stats = db.get_collection_stats()
    logger.info(f"Indexing complete: {stats}")
    return stats
