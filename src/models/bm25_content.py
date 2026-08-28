"""From-scratch BM25 implementation for content-based item similarity.

Builds a BM25-weighted term-document matrix over item description text,
used by `BM25ContentRecommender` to recommend items similar to a user's
past interactions based on text content alone (no collaborative signal).
"""

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from .content_common import ContentKNNBase

def compute_bm25_matrix(texts, k1=1.5, b=0.75):
    """Compute a sparse BM25-weighted term-document matrix.

    Args:
        texts (list[str]): Raw item description texts, one per item.
        k1 (float): Term frequency saturation parameter.
        b (float): Length normalization parameter.

    Returns:
        scipy.sparse.csr_matrix: BM25-weighted matrix of shape
            (n_items, n_vocab).
    """
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(texts)

    n_docs = X.shape[0]
    doc_lengths = np.asarray(X.sum(axis=1)).flatten()
    avg_doc_length = doc_lengths.mean() if doc_lengths.mean() > 0 else 1.0

    doc_freq = np.asarray((X > 0).sum(axis=0)).flatten()
    idf = np.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)

    coo = X.tocoo()
    tf = coo.data.astype(np.float64)
    rows = coo.row
    cols = coo.col

    row_len_norm = k1 * (1 - b + b * (doc_lengths[rows] / avg_doc_length))
    bm25_weights = idf[cols] * (tf * (k1 + 1)) / (tf + row_len_norm)

    bm25_matrix = csr_matrix((bm25_weights, (rows, cols)), shape=X.shape)
    return bm25_matrix

class BM25ContentRecommender(ContentKNNBase):
    """Content-based recommender using BM25-weighted item text vectors."""

    def build_item_vectors(self, items_df):
        """Build BM25 vectors from item description text.

        Args:
            items_df (pd.DataFrame): Item metadata; expects an
                'item_id_aciklama' text column if present, otherwise
                falls back to the last column.

        Returns:
            tuple: (bm25_matrix, item_ids) where item_ids gives the
                item id corresponding to each row of the matrix.
        """
        text_col = 'item_id_aciklama' if 'item_id_aciklama' in items_df.columns else items_df.columns[-1]
        texts = items_df[text_col].fillna("").astype(str).tolist()
        item_ids = items_df['item_id'].tolist()

        vectors = compute_bm25_matrix(texts)
        return vectors, item_ids
