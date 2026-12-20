import os
#specify the directory where the PDF files are stored
CORPUS_DIR = "./corpus"
#the file paths for the vector store and the chunks metadata
VECTORS_PATH = "vectors.npy"
#file storing the actual text fragments along with their metadata 
CHUNKS_PATH = "chunks.json"
MIN_SCORE = 0.3
# Tells the text splitter to divide large PDF pages into smaller parts
CHUNK_SIZE = 500
#specify the overlap between consecutive chunks to maintain context
CHUNK_OVERLAP = 50
#retrieve top 3 most similar text chunks
TOP_K = 3

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "openai/gpt-oss-20b"