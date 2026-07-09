"""
Retriever Module

Searches the vector database and returns
the most relevant document chunks.
"""

from app.vectordb.chroma_db import ChromaVectorDB
from app.utils.logger import get_logger

logger = get_logger(__name__)


class Retriever:

    def __init__(self):

        logger.info("Initializing Retriever...")

        self.vector_db = ChromaVectorDB()

    def retrieve(self, query: str, k: int = 5):
        """
        Retrieve the top-k most relevant chunks.
        """

        logger.info(f"Retrieving chunks for: {query}")

        results = self.vector_db.similarity_search(
            query=query,
            k=k
        )

        logger.info(
            f"Retrieved {len(results)} chunks."
        )

        return results

    def retrieve_text(self, query: str, k: int = 5):
        """
        Returns only the chunk text.
        Useful when building prompts.
        """

        docs = self.retrieve(query, k)

        return "\n\n".join(
            [doc.page_content for doc in docs]
        )