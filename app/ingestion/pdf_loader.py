"""
PDF Loader

Reads PDF files and extracts text.
"""

from langchain_community.document_loaders import PyPDFLoader

from app.utils.logger import get_logger

logger = get_logger(__name__)


class PDFLoader:
    """
    Loads PDF documents.
    """

    def load(self, file_path: str):
        """
        Reads a PDF and returns LangChain Document objects.
        """

        logger.info(f"Reading PDF: {file_path}")

        loader = PyPDFLoader(file_path)

        documents = loader.load()

        logger.info(f"Loaded {len(documents)} PDF pages.")

        return documents