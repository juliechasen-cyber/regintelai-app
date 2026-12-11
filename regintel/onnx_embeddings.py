"""ONNX embedder for the hosted demo.

The local pipeline embeds with Sentence Transformers, which pulls in PyTorch and
transformers — about 750 MB installed, measured. ChromaDB ships the *same* model,
``all-MiniLM-L6-v2``, as a 79 MB ONNX build, so the demo uses that instead and
queries the index committed to this repo unchanged.

The two are numerically equivalent, not merely similar: cosine similarity between
the two embeddings of the same string is 1.000000, and the two agree on the top-5
ranking for every query checked against this index. ``scripts/verify_parity.py``
re-runs that check.

Unlike ``regintel.embeddings.build_embedder``, this module has no fallback. The
hashing fallback there is right for offline tests, but against a MiniLM index it
would return confident nonsense — well-formatted passages with meaningless
similarity scores. A demo that fails to start is recoverable; one that quietly
returns garbage citations is not.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2 (ChromaDB ONNX build)"
DIMENSION = 384


class OnnxMiniLMEmbedder:
    """Query embedder backed by ChromaDB's bundled ONNX MiniLM."""

    name = MODEL_NAME
    dimension = DIMENSION

    def __init__(self) -> None:
        from chromadb.utils import embedding_functions

        self._fn = embedding_functions.ONNXMiniLM_L6_V2()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(self._fn(list(texts)), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != DIMENSION:
            raise RuntimeError(
                f"expected (n, {DIMENSION}) embeddings, got {vectors.shape}"
            )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32)
