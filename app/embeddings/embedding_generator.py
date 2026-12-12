"""
Embedding Generator
===================

Generates semantic embeddings for document chunks and queries using
SentenceTransformers (default: BAAI/bge-base-en-v1.5).
"""

from functools import lru_cache
from typing import List

import torch
from sentence_transformers import SentenceTransformer

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingGenerator:
    """
    Generates normalized embeddings for document chunks and search queries.
    """

    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(
            f"Loading embedding model '{model_name}' on device '{self.device}'..."
        )
        self.model = SentenceTransformer(model_name, device=self.device)

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        """
        Generate normalized embeddings for a list of strings.
        """
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Generate a normalized embedding for a single search query.
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        return self.embed_texts([query.strip()], batch_size=1)[0]

    def generate_embeddings(
        self,
        chunks: List[dict],
        batch_size: int = 32,
    ) -> List[dict]:
        """
        Attach an `embedding` list to each chunk dictionary.
        """
        if not chunks:
            return []

        texts = [chunk["text"] for chunk in chunks]
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embed_texts(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
        )

        embedded_chunks = []
        for chunk, embedding in zip(chunks, embeddings):
            new_chunk = chunk.copy()
            new_chunk["embedding"] = embedding
            embedded_chunks.append(new_chunk)

        logger.info("Embedding generation complete.")
        return embedded_chunks


@lru_cache(maxsize=2)
def get_embedding_generator(
    model_name: str = settings.EMBEDDING_MODEL,
) -> EmbeddingGenerator:
    """
    Return a cached EmbeddingGenerator instance per model name.
    """
    return EmbeddingGenerator(model_name=model_name)
