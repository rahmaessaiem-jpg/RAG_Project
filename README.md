# RAG Mini-Project: Impact of Short-Form Media on the Brain

## Description
A RAG (Retrieval-Augmented Generation) document assistant built with Python and Streamlit. It answers questions about research papers on the effects of short-form video consumption on attention, memory and cognitive function.

Answers are grounded in the provided corpus and come with their sources (document name and page number). When the corpus does not contain the answer, the assistant says so.

---

## Features
- **Loading & parsing**: extracts and cleans text from PDFs with PyMuPDF.
- **Chunking & metadata**: splits text into 500-character chunks (50 overlap) with LangChain, keeping `source` and `page` for each chunk.
- **Embeddings**: dense vectors computed with Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions).
- **Indexing & retrieval**: vectors stored with NumPy (`vectors.npy` + `chunks.json`), top-k search by cosine similarity.
- **Grounded generation**: Groq API, model set in `config.py`, temperature 0.0. The prompt forces answers from the retrieved passages only, with source and page citations.
- **Insufficient information handling**: if the best similarity score is below `MIN_SCORE`, the LLM is not called and the assistant replies that the information is not in the corpus. The prompt also instructs the LLM to say so when the passages do not answer the question.
- **Streamlit interface**: chat UI, session history, and a diagnostic sidebar showing the retrieved chunks with their scores.

---

## Project Structure

```text
RAG_proj/
├── corpus/            # PDF source documents
├── app.py             # Streamlit interface
├── ingestion.py       # PDF loading/cleaning, then builds the index (run once)
├── indexing.py        # Chunking, embeddings, vector store creation
├── retrieval.py       # Top-k cosine similarity retrieval
├── generation.py      # Prompt construction and Groq API call
├── config.py          # Settings (chunk size, top-k, models, threshold)
├── requirements.txt   # Python dependencies
├── SOURCES.md         # Links/references of the corpus documents
└── README.md
```

---

## Installation

1. Clone the repository:
```bash
git clone https://github.com/rahmaessaiem-jpg/RAG_Project.git
cd RAG_Project
```

2. Install the dependencies:
```bash
pip install -r requirements.txt
```

3. Set your Groq API key (free at console.groq.com) as an environment variable, in the same terminal you will use to run the app. The key is never stored in the code.

Windows (PowerShell):
```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
```
Mac/Linux:
```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

---

## Usage

1. Build the index (once, or after changing the corpus):
```bash
python ingestion.py
```
This creates `vectors.npy` and `chunks.json`. (The app also builds them automatically on first launch if they are missing.)

2. Launch the app:
```bash
streamlit run app.py
```
3. Open http://localhost:8501.

---

## Configuration (`config.py`)
in config.py put your genrated key here:
GROQ_API_KEY = os.getenv("your_key")

| Setting | Value | Role |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 50 | Chunking |
| `TOP_K` | 3 | Number of retrieved chunks |
| `MIN_SCORE` | 0.3 | Below this, answer "not in corpus" |
| `EMBEDDING_MODEL_NAME` | all-MiniLM-L6-v2 | Embeddings |
| `LLM_MODEL` | see config.py | Groq model |


---

## Technology Choices
- **Streamlit**: fast way to build a chat interface with session state.
- **PyMuPDF**: fast and reliable text extraction with page numbers.
- **LangChain Text Splitters**: recursive splitting that respects sentence and paragraph boundaries.
- **Sentence Transformers (all-MiniLM-L6-v2)**: small, free, runs locally, good for English text.
- **NumPy vector store**: the corpus is small (a few hundred to a few thousand chunks), so exact cosine search is instant and needs no extra dependency.
- **Groq API**: free tier and very fast inference, temperature 0.0 for deterministic, focused answers.

---

## Corpus
## Corpus

| # | Document | Format | Pages | Source (download link) |
|---|---|---|---|---|
| 1 | Fragmented learning from short videos modulates neural activity and connectivity during memory retrieval | PDF | 8 | https://www.nature.com/articles/s41539-025-00399-y |
| 2 | Scroll immersion and short-form video use: Predictors of attention, memory, and fatigue among Saudi social media users | PDF | 16 | https://www.sciencedirect.com/science/article/pii/S0001691825009874 |
| 3 | Rizwan Shaheer, master's thesis on attention span dynamics in short-form social media content (Tampere University) | PDF | 75 | https://trepo.tuni.fi/bitstream/handle/10024/230651/RizwanShaheer.pdf?sequence=2 |
| 4 | Taming the endless scroll? Short-form videos, digital routines and neurocognitive outcomes in youth: a systematic literature review | PDF | 17 | https://link.springer.com/article/10.1007/s00787-026-03083-7 |

All documents are publicly accessible; each PDF is stored in `corpus/` under the file name used for citations.

## Limitations
- Answers depend on the quality of PDF text extraction .
- The similarity threshold (`MIN_SCORE`) was tuned manually on a few test questions.

## author
Rahma Essaiem 5 DS Anglo
