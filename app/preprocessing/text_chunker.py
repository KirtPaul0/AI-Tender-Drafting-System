"""
Text Chunker
============

Purpose
-------
Split documents into smaller chunks while enriching each
chunk with useful metadata for retrieval.

Author:
AI Tender Drafting System

Version:
2.0.0
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.metadata.metadata_extractor import MetadataExtractor


class TextChunker:

    def __init__(
        self,
        chunk_size=1000,
        chunk_overlap=200,
    ):

        self.metadata = MetadataExtractor()

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def split_documents(self, documents):

        chunks = []

        global_chunk_counter = 1

        prefix_map = {
            "GCC": "GCC",
            "PROCUREMENT_MANUAL": "PROC",
            "TENDER_TEMPLATE": "TEMP",
            "UNKNOWN": "DOC"
        }

        for document in documents:

            split_text = self.splitter.split_text(document["text"])

            document_metadata = self.metadata.get_document_metadata(
                document["source"]
            )

            prefix = prefix_map.get(
                document_metadata["document_type"],
                "DOC"
            )

            for chunk_number, chunk_text in enumerate(split_text, start=1):

                chunk = {

                    # IDs
                    "chunk_id": f"{prefix}-{global_chunk_counter:06d}",

                    # Original document info
                    "source": document["source"],
                    "page": document["page"],

                    # Chunk info
                    "chunk_number": chunk_number,
                    "total_chunks_in_page": len(split_text),

                    # Extraction
                    "extraction_method": document.get(
                        "extraction_method",
                        "unknown"
                    ),

                    # Text
                    "text": chunk_text.strip()

                }

                # Automatically enrich with metadata
                chunk = self.metadata.enrich_chunk(chunk)

                chunks.append(chunk)

                global_chunk_counter += 1

        return chunks