"""
TXT Loader

Reads plain text files.
"""

from langchain_community.document_loaders import TextLoader

from app.utils.logger import get_logger

logger = get_logger(__name__)


class TXTLoader:
    """
    Loads TXT documents.
    """

    def load(self, file_path: str):

        logger.info(f"Reading TXT: {file_path}")

        loader = TextLoader(file_path, encoding="utf-8")

        documents = loader.load()

        logger.info("TXT loaded successfully.")

        return documents