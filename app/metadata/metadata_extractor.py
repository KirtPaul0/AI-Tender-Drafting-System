"""
Metadata Extractor
==================

Purpose
-------
Extract and enrich metadata from document chunks before
they are embedded into the vector database.

Author:
AI Tender Drafting System

Version:
2.0.0
"""

import re


class MetadataExtractor:

    def __init__(self):
        pass

    def get_document_metadata(self, source_name: str) -> dict:

        source = source_name.lower()

        metadata = {
            "document_name": source_name,
            "document_type": "UNKNOWN",
            "knowledge_role": "GENERAL",
            "revision": None,
        }

        # -------------------------------
        # GCC
        # -------------------------------

        if "gcc" in source:

            metadata["document_type"] = "GCC"
            metadata["knowledge_role"] = "RULES"

            match = re.search(r"(\d{4})", source)

            if match:
                metadata["revision"] = match.group(1)

        # -------------------------------
        # Procurement Manual
        # -------------------------------

        elif "procurement" in source:

            metadata["document_type"] = "PROCUREMENT_MANUAL"
            metadata["knowledge_role"] = "PROCEDURE"

            rev = re.search(r"r\d+", source)

            if rev:
                metadata["revision"] = rev.group().upper()

        # -------------------------------
        # Tender Template
        # -------------------------------

        else:

            metadata["document_type"] = "TENDER_TEMPLATE"
            metadata["knowledge_role"] = "TEMPLATE"

        return metadata

    # ======================================================

    def extract_section(self, text: str):

        """
        Attempt to extract a heading/section title.
        """

        lines = text.split("\n")

        for line in lines[:8]:

            line = line.strip()

            if len(line) < 4:
                continue

            if len(line) > 100:
                continue

            if line.isupper():
                return line.title()

            if re.match(r"^\d+(\.\d+)*\s+", line):
                return line

        return None

    # ======================================================

    def extract_clause(self, text: str):

        """
        Extract clause numbers such as

        5

        5.2

        5.2.1
        """

        match = re.search(
            r"\b\d+(\.\d+)*\b",
            text
        )

        if match:

            return match.group()

        return None

    # ======================================================

    def enrich_chunk(self, chunk: dict) -> dict:

        metadata = self.get_document_metadata(
            chunk["source"]
        )

        chunk.update(metadata)

        chunk["section"] = self.extract_section(
            chunk["text"]
        )

        chunk["clause"] = self.extract_clause(
            chunk["text"]
        )

        return chunk