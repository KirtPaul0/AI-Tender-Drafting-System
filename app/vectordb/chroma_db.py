"""
Chroma Vector Database

Stores and retrieves document embeddings.
"""

from langchain_chroma import Chroma

from app.config.settings import Settings
from app.embeddings.embedder import EmbeddingEngine
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ChromaVectorDB:
    """
    Handles the Chroma database.
    """

    def __init__(self):

        logger.info("Initializing Chroma Database...")

        embedding_model = EmbeddingEngine().get_embedding_model()

        self.db = Chroma(
            collection_name=Settings.COLLECTION_NAME,
            embedding_function=embedding_model,
            persist_directory=str(Settings.VECTOR_DB_DIR),
        )

        logger.info("Chroma initialized.")

    def add_documents(self, documents):
        """
        Adds document chunks into Chroma.
        """

        logger.info(
            f"Adding {len(documents)} chunks..."
        )

        self.db.add_documents(documents)

        logger.info("Documents added.")

    def similarity_search(self, query, k=5):
        """
        Returns the top-k most similar chunks.
        """

        logger.info(
            f"Searching for: {query}"
        )

        return self.db.similarity_search(
            query,
            k=k
        )

    def get_database(self):
        """
        Returns the Chroma object.
        """

        return self.db