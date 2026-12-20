import json
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import config


def build_vector_store(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = []
    for doc in documents:
        for text in splitter.split_text(doc["text"]):
            chunks.append({
                "content": text,
                "source": doc["metadata"]["source"],
                "page": doc["metadata"]["page"],
            })

    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    vecs = model.encode([c["content"] for c in chunks],
                        normalize_embeddings=True, show_progress_bar=True).astype("float32")

    np.save(config.VECTORS_PATH, vecs)
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    return len(chunks)