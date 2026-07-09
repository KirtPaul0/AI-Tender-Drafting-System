"""
Embedding Engine

Converts text chunks into vector embeddings.
"""

from langchain_huggingface import HuggingFaceEmbeddings

from app.config.settings import Settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingEngine:
    """
    Creates embeddings using a HuggingFace model.
    """

    def __init__(self):

        logger.info(
            f"Loading embedding model: {Settings.EMBEDDING_MODEL}"
        )

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=Settings.EMBEDDING_MODEL,
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        logger.info("Embedding model loaded.")

    def get_embedding_model(self):

        return self.embedding_model