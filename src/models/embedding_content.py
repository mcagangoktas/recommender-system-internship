"""
embedding_content.py
---------------------
Content-based filtering with SEMANTIC embedding models (SBERT, BGE-M3),
as opposed to BM25's word-matching approach.

Multilingual models are used deliberately since the data is in Turkish:
'paraphrase-multilingual-MiniLM-L12-v2' for SBERT, 'BAAI/bge-m3' for the
LLM-based model. Both are pretrained (not implemented from scratch, unlike
ALS/BM25) and are downloaded from Hugging Face on first run.
"""

from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .content_common import ContentKNNBase


class EmbeddingContentRecommender(ContentKNNBase):
    """Generic embedding model that takes the model name as a parameter.
    The SBERT and LLM-based (BGE-M3) subclasses only change the default
    model name -- the rest of the logic is identical."""

    DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_MAX_SEQ_LENGTH = None  # None = use the model's own default

    def __init__(self, model_name: str = None, n_neighbors: int = 80, weights: dict = None,
                 batch_size: int = None, max_seq_length: int = None,
                 use_purchase_only_with_click_boost: bool = True,
                 use_faiss: bool = False, faiss_index_path: str = None,
                 faiss_reduce_dim: int = 128):
        super().__init__(n_neighbors=n_neighbors, weights=weights,
                          use_purchase_only_with_click_boost=use_purchase_only_with_click_boost,
                          use_faiss=use_faiss, faiss_index_path=faiss_index_path,
                          faiss_reduce_dim=faiss_reduce_dim)
        self.model_name = model_name or self.DEFAULT_MODEL_NAME
        self.batch_size = batch_size or self.DEFAULT_BATCH_SIZE
        self.max_seq_length = max_seq_length or self.DEFAULT_MAX_SEQ_LENGTH
        self._encoder: SentenceTransformer | None = None

    def build_item_vectors(self, items_df: pd.DataFrame) -> Tuple[object, list]:
        text_col = "item_id_aciklama" if "item_id_aciklama" in items_df.columns else items_df.columns[-1]
        texts = items_df[text_col].fillna("").astype(str).tolist()
        item_ids = items_df["item_id"].tolist()

        print(f"  [{self.__class__.__name__}] loading model '{self.model_name}' "
              f"(downloaded from the internet on first run, may take a few minutes)...")
        # Use MPS/CUDA if available, otherwise CPU (avoids silently falling
        # back to a very slow CPU run on Apple Silicon).
        import torch
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        print(f"  [{self.__class__.__name__}] device: {device}")
        self._encoder = SentenceTransformer(self.model_name, device=device)

        # Cap sequence length to avoid OOM on models with very high defaults (e.g. BGE-M3: 8192 tokens).
        if self.max_seq_length is not None:
            self._encoder.max_seq_length = self.max_seq_length

        print(f"  [{self.__class__.__name__}] encoding {len(texts)} item descriptions...")
        vectors = self._encoder.encode(
            texts,
            show_progress_bar=True,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # for consistency with cosine similarity
        )
        return vectors, item_ids


class SBERTContentRecommender(EmbeddingContentRecommender):
    """Classic/mid-tier semantic embedding. 2019-era architecture, fast and
    lightweight, but a less deep language understanding than modern
    LLM-based models."""
    DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    DEFAULT_BATCH_SIZE = 64
    DEFAULT_MAX_SEQ_LENGTH = None  # already worked fine, left untouched


class LLMEmbeddingContentRecommender(EmbeddingContentRecommender):
    """Modern, large-scale, LLM-based multilingual embedding model (BGE-M3).
    Can be thought of as SBERT's next generation: a larger, stronger, and
    newer (2024) transformer architecture."""
    DEFAULT_MODEL_NAME = "BAAI/bge-m3"
    DEFAULT_BATCH_SIZE = 16   # reduced batch size again since seq_length goes up to 1024 (memory balance)
    DEFAULT_MAX_SEQ_LENGTH = 1024  # measured: 99% of descriptions are <=983 tokens; 512 truncated 18.22% of them
