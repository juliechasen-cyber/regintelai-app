"""Check that the ONNX query embedder matches the one that built the index.

The committed index was embedded with sentence-transformers
``all-MiniLM-L6-v2``; the demo queries it with ChromaDB's ONNX build of the same
model. This script is the evidence that the swap is safe. It needs
sentence-transformers installed, so it runs on a dev machine, not in the demo
container.

    python scripts/verify_parity.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from regintel.config import Config
from regintel.onnx_embeddings import OnnxMiniLMEmbedder
from regintel.vectorstore import ChromaVectorStore

QUERIES = [
    "Who is a beneficial owner under the CDD rule?",
    "When must a bank file a SAR?",
    "currency transaction report threshold",
    "customer identification program requirements",
    "What are the recordkeeping rules for funds transfers?",
]


def main() -> int:
    from sentence_transformers import SentenceTransformer

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config = Config.from_env()
    store = ChromaVectorStore(os.path.join(root, "data", "chroma"),
                              config.collection_name)
    print(f"index: {store.count()} chunks, {len(store.list_documents())} documents")

    onnx = OnnxMiniLMEmbedder().embed(QUERIES)
    st_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    reference = st_model.encode(QUERIES, convert_to_numpy=True,
                                normalize_embeddings=True).astype(np.float32)

    failures = 0
    for query, a, b in zip(QUERIES, onnx, reference):
        cosine = float(np.dot(a, b))
        onnx_ids = [r.chunk.chunk_id for r in store.query(a, 5)]
        ref_ids = [r.chunk.chunk_id for r in store.query(b, 5)]
        same = onnx_ids == ref_ids
        failures += (cosine < 0.999) or (not same)
        print(f"  cos={cosine:.6f}  same top-5={same}  {query[:44]}")

    print("FAIL" if failures else "OK — embeddings and rankings match")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
