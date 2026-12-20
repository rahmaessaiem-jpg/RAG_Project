import json
import numpy as np
from sentence_transformers import SentenceTransformer
import config

_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
_vecs = np.load(config.VECTORS_PATH)
with open(config.CHUNKS_PATH, encoding="utf-8") as f:
    _chunks = json.load(f)


def retrieve_top_k_chunks(query: str, top_k: int = config.TOP_K):
    q = _model.encode([query], normalize_embeddings=True).astype("float32")[0]
    scores = _vecs @ q                      # cosine similarity (vectors are normalized)
    top_ids = np.argsort(-scores)[:top_k]
    results = []
    for i in top_ids:
        chunk = dict(_chunks[i])
        chunk["score"] = float(scores[i])
        results.append(chunk)
    return results