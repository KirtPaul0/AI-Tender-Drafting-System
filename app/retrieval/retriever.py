"""
Retriever Module
================

Searches ChromaDB and returns the most relevant document chunks, with optional
filtering by document type (`GCC`, `PROCUREMENT_MANUAL`, `TENDER_TEMPLATE`).
"""

from typing import Dict, List, Optional

from app.utils.logger import get_logger
from app.vectordb.chroma_db import ChromaVectorDB, RetrievedChunk

logger = get_logger(__name__)


class Retriever:
    """
    Retrieves and formats grounded chunks from the tender knowledge base.
    """

    def __init__(self, vector_db: Optional[ChromaVectorDB] = None):
        logger.info("Initializing Retriever...")
        self.vector_db = vector_db or ChromaVectorDB()

    @staticmethod
    def _build_where_filter(
        document_types: Optional[List[str]] = None,
        knowledge_roles: Optional[List[str]] = None,
    ) -> Optional[dict]:
        clauses = []
        if document_types:
            if len(document_types) == 1:
                clauses.append({"document_type": document_types[0]})
            else:
                clauses.append({"document_type": {"$in": document_types}})

        if knowledge_roles:
            if len(knowledge_roles) == 1:
                clauses.append({"knowledge_role": knowledge_roles[0]})
            else:
                clauses.append({"knowledge_role": {"$in": knowledge_roles}})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def retrieve(
        self,
        query: str,
        k: int = 5,
        document_types: Optional[List[str]] = None,
        knowledge_roles: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """
        Retrieve the top-k most relevant chunks, optionally filtered by metadata.
        """
        where = self._build_where_filter(document_types, knowledge_roles)
        logger.info(f"Retrieving up to {k} chunks (filter={where}) for: {query}")
        results = self.vector_db.similarity_search(query=query, k=k, where=where)
        logger.info(f"Retrieved {len(results)} chunks.")
        return results

    def retrieve_by_document_types(
        self,
        queries: List[str],
        document_types: List[str],
        k_per_query: int = 4,
    ) -> List[RetrievedChunk]:
        """
        Run multiple targeted queries for specific document types and deduplicate
        results by chunk_id while preserving order.
        """
        seen_ids = set()
        collected: List[RetrievedChunk] = []

        for doc_type in document_types:
            for query in queries:
                hits = self.retrieve(
                    query=query,
                    k=k_per_query,
                    document_types=[doc_type],
                )
                for hit in hits:
                    cid = hit.metadata.get("chunk_id") or (
                        hit.metadata.get("source"),
                        hit.metadata.get("page"),
                        hit.page_content[:80],
                    )
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    collected.append(hit)

        return collected

    @staticmethod
    def format_chunks(docs: List[RetrievedChunk]) -> str:
        """
        Format retrieved chunks with source/page/section/clause citations for LLM prompts.
        """
        if not docs:
            return ""

        formatted_blocks: List[str] = []
        for idx, doc in enumerate(docs, start=1):
            meta = doc.metadata or {}
            doc_type = meta.get("document_type", "UNKNOWN")
            source = meta.get("source", "Unknown")
            page = meta.get("page", "?")
            section = meta.get("section")
            clause = meta.get("clause")

            header_parts = [f"[{idx}] Type: {doc_type}", f"Source: {source}", f"Page: {page}"]
            if section:
                header_parts.append(f"Section: {section}")
            if clause:
                header_parts.append(f"Clause: {clause}")

            formatted_blocks.append(
                f"{' | '.join(header_parts)}\n{doc.page_content.strip()}"
            )

        return "\n\n---\n\n".join(formatted_blocks)

    def retrieve_text(
        self,
        query: str,
        k: int = 5,
        document_types: Optional[List[str]] = None,
    ) -> str:
        """
        Return formatted chunk text for building grounded LLM prompts.
        """
        docs = self.retrieve(query, k=k, document_types=document_types)
        return self.format_chunks(docs)
