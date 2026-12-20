import os
import fitz  # PyMuPDF
import config


def load_and_parse_documents(corpus_dir: str):
    documents = []
    for file_name in sorted(os.listdir(corpus_dir)):
        if not file_name.lower().endswith(".pdf"):
            continue
        file_path = os.path.join(corpus_dir, file_name)
        doc = fitz.open(file_path)
        for page_num in range(len(doc)):
            raw_text = doc[page_num].get_text()
            clean_text = " ".join(raw_text.split())
            if clean_text:
                documents.append({
                    "text": clean_text,
                    "metadata": {"source": file_name, "page": page_num + 1},
                })
        doc.close()
    return documents


if __name__ == "__main__":
    from indexing import build_vector_store

    docs = load_and_parse_documents(config.CORPUS_DIR)
    print(f"{len(docs)} pages loaded")
    n = build_vector_store(docs)
    print(f"{n} chunks indexed")