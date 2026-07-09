"""
Text Chunker

Splits LangChain documents into smaller chunks
for embedding generation.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.config.settings import Settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class TextChunker:
    """
    Splits documents into chunks.
    """

    def __init__(self):

        self.text_splitter = RecursiveCharacterTextSplitter(

            chunk_size=Settings.CHUNK_SIZE,

            chunk_overlap=Settings.CHUNK_OVERLAP,

            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

        logger.info("Text Chunker initialized.")

    def split_documents(self, documents):

        logger.info(
            f"Splitting {len(documents)} documents..."
        )

        chunks = self.text_splitter.split_documents(
            documents
        )

        logger.info(
            f"Created {len(chunks)} chunks."
        )

        return chunks