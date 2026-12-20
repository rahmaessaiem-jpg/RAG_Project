import os
import streamlit as st
import config

st.set_page_config(page_title="RAG Brain & Attention Assistant", layout="wide")
st.title("Impact of short content on brain and attention")

# Build the vector store on first run
if not (os.path.exists(config.VECTORS_PATH) and os.path.exists(config.CHUNKS_PATH)):
    from ingestion import load_and_parse_documents
    from indexing import build_vector_store
    with st.spinner("Indexation des documents (première exécution)..."):
        docs = load_and_parse_documents(config.CORPUS_DIR)
        build_vector_store(docs)
    st.success("Indexation terminée !")

# Imported after the build, because retrieval loads the index at import time
from retrieval import retrieve_top_k_chunks
from generation import generate_rag_answer

NOT_FOUND = "L'information demandée n'est pas présente dans le corpus."

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_query = st.chat_input("Ask your question about the scientific studies...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    retrieved_chunks = retrieve_top_k_chunks(user_query)

    with st.sidebar.expander("🔍 Diagnostic Mode: Retrieved Chunks", expanded=False):
        for idx, chunk in enumerate(retrieved_chunks, 1):
            st.write(f"**Chunk {idx}** ({chunk['source']}, Page {chunk['page']}) "
                     f"- score: {chunk['score']:.2f}")
            st.info(chunk["content"])

    # Not enough relevant info -> skip the LLM
    if not retrieved_chunks or retrieved_chunks[0]["score"] < config.MIN_SCORE:
        full_response = NOT_FOUND
    else:
        with st.spinner("Generating the response..."):
            answer_text, sources = generate_rag_answer(user_query, retrieved_chunks)
        full_response = f"{answer_text}\n\n**Sources consulted:**\n" + "\n".join(
            f"- {s}" for s in sources
        )

    with st.chat_message("assistant"):
        st.markdown(full_response)
    st.session_state.messages.append({"role": "assistant", "content": full_response})