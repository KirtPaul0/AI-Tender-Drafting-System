"""
Chroma Vector Database
======================

Stores and retrieves document chunk embeddings using ChromaDB and the local
SentenceTransformer embedding generator.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

import chromadb

from app.config.settings import settings
from app.embeddings.embedding_generator import get_embedding_generator
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """
    Normalized retrieval result matching the `.page_content` and `.metadata`
    interface expected across the retriever and tests.
    """

    page_content: str
    metadata: Dict[str, Any]
    score: Optional[float] = None


def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep only Chroma-compatible scalar metadata values (str, int, float, bool).
    """
    cleaned: Dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


class ChromaVectorDB:
    """
    Manages persistent ChromaDB storage and similarity search.
    """

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.persist_directory = str(persist_directory or settings.VECTOR_DB_DIR)
        self.collection_name = collection_name or settings.COLLECTION_NAME

        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Initializing ChromaDB at '{self.persist_directory}' "
            f"(collection='{self.collection_name}')..."
        )

        self.embedder = get_embedding_generator(settings.EMBEDDING_MODEL)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB ready ({self.collection.count()} chunks currently indexed)."
        )

    def count(self) -> int:
        """
        Return the number of indexed chunks in the collection.
        """
        return self.collection.count()

    def clear(self) -> None:
        """
        Delete and recreate the collection.
        """
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Cleared ChromaDB collection '{self.collection_name}'.")

    def add_chunks(self, chunks: List[dict], batch_size: int = 64) -> int:
        """
        Embed and upsert chunk dicts (from TextChunker) into ChromaDB.
        """
        valid_chunks = [c for c in chunks if c.get("text", "").strip()]
        if not valid_chunks:
            return 0

        logger.info(f"Indexing {len(valid_chunks)} chunks into ChromaDB...")
        added = 0

        for start in range(0, len(valid_chunks), batch_size):
            batch = valid_chunks[start : start + batch_size]
            texts = [c["text"] for c in batch]
            ids = [str(c.get("chunk_id") or uuid.uuid4()) for c in batch]
            metadatas = [
                _sanitize_metadata({k: v for k, v in c.items() if k not in ("text", "embedding")})
                for c in batch
            ]

            embeddings = (
                [c["embedding"] for c in batch]
                if all("embedding" in c for c in batch)
                else self.embedder.embed_texts(texts, batch_size=batch_size)
            )

            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            added += len(batch)

        logger.info(f"Indexed {added} chunks successfully.")
        return added

    def add_documents(self, documents: List[Any], batch_size: int = 64) -> int:
        """
        Add either chunk dicts or Document-like objects (with page_content/metadata).
        """
        if not documents:
            return 0

        normalized: List[dict] = []
        for idx, doc in enumerate(documents, start=1):
            if isinstance(doc, dict):
                normalized.append(doc)
            else:
                meta = dict(getattr(doc, "metadata", {}) or {})
                meta["text"] = getattr(doc, "page_content", "")
                meta.setdefault("chunk_id", f"DOC-{idx:06d}")
                normalized.append(meta)

        return self.add_chunks(normalized, batch_size=batch_size)

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedChunk]:
        """
        Return the top-k most similar chunks, optionally filtered by Chroma `where` metadata.
        """
        total = self.collection.count()
        if total == 0:
            logger.warning("ChromaDB collection is empty; returning no results.")
            return []

        query_embedding = self.embedder.embed_query(query)
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self.collection.query(**query_kwargs)
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: List[RetrievedChunk] = []
        for text, meta, dist in zip(docs, metas, distances):
            similarity = 1.0 - float(dist) if dist is not None else None
            results.append(
                RetrievedChunk(
                    page_content=text,
                    metadata=meta or {},
                    score=similarity,
                )
            )
        return results

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Return total chunk count and document type breakdown.
        """
        total = self.collection.count()
        if total == 0:
            return {"total_chunks": 0, "by_document_type": {}, "sources": []}

        meta_rows = self.collection.get(include=["metadatas"]).get("metadatas") or []
        by_type: Dict[str, int] = {}
        sources = set()
        for meta in meta_rows:
            if not meta:
                continue
            doc_type = str(meta.get("document_type", "UNKNOWN"))
            by_type[doc_type] = by_type.get(doc_type, 0) + 1
            if meta.get("source"):
                sources.add(str(meta["source"]))

        return {
            "total_chunks": total,
            "by_document_type": by_type,
            "sources": sorted(sources),
        }
