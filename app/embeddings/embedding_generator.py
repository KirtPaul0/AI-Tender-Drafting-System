"""
Embedding Generator
===================

Purpose
-------
Generate semantic embeddings for document chunks using
the BAAI/bge-base-en-v1.5 embedding model.

Features
--------
- Automatic GPU detection
- CPU fallback
- Batch embedding generation
- Progress display
- Future-ready for ChromaDB

Author:
AI Tender Drafting System

Version:
1.0.0
"""

from typing import List

import torch
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """
    Generates embeddings for document chunks.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5"
    ):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print("=" * 60)
        print("Embedding Generator")
        print("=" * 60)
        print(f"Model  : {model_name}")
        print(f"Device : {self.device}")
        print()

        self.model = SentenceTransformer(
            model_name,
            device=self.device,
        )

    def generate_embeddings(
        self,
        chunks: List[dict],
        batch_size: int = 32,
    ) -> List[dict]:
        """
        Generate embeddings for every chunk.

        Parameters
        ----------
        chunks : List[dict]

        batch_size : int

        Returns
        -------
        List[dict]
        """

        if not chunks:
            return []

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        print(f"Generating embeddings for {len(texts)} chunks...\n")

        embeddings = self.model.encode(

            texts,

            batch_size=batch_size,

            show_progress_bar=True,

            convert_to_numpy=True,

            normalize_embeddings=True,

        )

        embedded_chunks = []

        for chunk, embedding in zip(chunks, embeddings):

            new_chunk = chunk.copy()

            new_chunk["embedding"] = embedding.tolist()

            embedded_chunks.append(new_chunk)

        print("\nEmbedding generation complete.\n")

        return embedded_chunks