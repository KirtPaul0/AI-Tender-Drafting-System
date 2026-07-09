"""
DOCX Loader

Reads Microsoft Word documents.
"""

from langchain_community.document_loaders import Docx2txtLoader

from app.utils.logger import get_logger

logger = get_logger(__name__)


class DOCXLoader:
    """
    Loads DOCX documents.
    """

    def load(self, file_path: str):

        logger.info(f"Reading DOCX: {file_path}")

        loader = Docx2txtLoader(file_path)

        documents = loader.load()

        logger.info(f"Loaded DOCX successfully.")

        return documents