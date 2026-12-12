"""
Document Loader

Responsible for:
- Validating uploaded files
- Detecting document type
- Routing files to the correct parser
"""

from pathlib import Path

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """
    Loads supported documents and routes them
    to the appropriate parser.
    """

    def __init__(self):
        logger.info("Document Loader initialized.")

    def validate_file(self, file_path: str) -> bool:
        """
        Check whether the uploaded file is supported.
        """

        extension = Path(file_path).suffix.lower()

        if extension in settings.SUPPORTED_EXTENSIONS:
            logger.info(f"Supported file detected: {file_path}")
            return True

        logger.warning(f"Unsupported file type: {file_path}")
        return False

    def detect_file_type(self, file_path: str) -> str:
        """
        Returns the file extension.
        """

        return Path(file_path).suffix.lower()

    def load_document(self, file_path: str):
        """
        Routes the file to the correct parser.
        """

        if not self.validate_file(file_path):
            raise ValueError("Unsupported file format.")

        file_type = self.detect_file_type(file_path)

        if file_type == ".pdf":
            from app.ingestion.pdf_loader import PDFLoader

            loader = PDFLoader()

        elif file_type == ".docx":
            from app.ingestion.docx_loader import DOCXLoader

            loader = DOCXLoader()

        elif file_type == ".txt":
            from app.ingestion.txt_loader import TXTLoader

            loader = TXTLoader()

        else:
            raise ValueError(f"Unknown file type: {file_type}")

        logger.info(f"Using {loader.__class__.__name__}")

        return loader.load(file_path)