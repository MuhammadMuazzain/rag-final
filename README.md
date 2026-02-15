# RAG Document Intelligence System

A smart system that reads your documents (PDFs, Word files, text files) and answers questions about them accurately. Think of it as a search engine that actually **understands** your documents and gives you real answers — not just links.

---

## What Does This System Do?

Imagine you have a big pile of manuals, regulations, or technical documents. You want to ask questions like:

- *"What is the maximum temperature for this component?"*
- *"What does section 3.2 of the safety manual say?"*
- *"What are the maintenance steps for the hydraulic system?"*

This system **reads all your documents**, **remembers the content**, and **answers your questions** using only what's actually written in those documents. It won't make stuff up.

---

## How Does It Work? (Simple Explanation)

Here's what happens step by step:

### When You Upload a Document:

1. **Parsing** — The system reads the document (PDF, Word, or text file) and pulls out all the text
2. **Chunking** — It breaks the text into smaller, meaningful pieces (like paragraphs). This is called "semantic chunking" — it splits at natural boundaries so each piece makes sense on its own
3. **Embedding** — Each piece of text is converted into a list of numbers (called a "vector") that captures its meaning. Similar texts get similar numbers
4. **Storing** — These numbers are saved in a special database (ChromaDB) that's designed to find similar things fast

### When You Ask a Question:

1. **Your question gets converted** into numbers the same way
2. **Vector Search** — The system quickly finds the 20 most similar pieces of text from all your documents (this is the "broad search")
3. **Reranking** — A smarter model reads your question alongside each result and picks the 5 best matches (this is the "precise search")
4. **Answer Generation** — The best matches are sent to an AI model (GPT-4o-mini) along with your question. The AI writes a clear answer using **only** the information from your documents
5. **You get the answer** plus references to exactly which documents and pages it came from

---

## Features

| Feature | What It Does |
|---|---|
| **Text Search** | Ask any question in plain text |
| **Image Search** | Upload an image (photo of a page, diagram, etc.) and the system figures out what to search for |
| **Document Search** | Upload a document and find related information in your knowledge base |
| **Voice Search** | Upload an audio recording of your question |
| **Streaming Answers** | See the answer appear word by word in real-time (no waiting) |
| **Multi-Stage Retrieval** | First finds rough matches, then picks the best ones with a smarter model |
| **Source Citations** | Every answer tells you which document and page it came from |
| **Rate Limiting** | Prevents overuse — max 30 requests per minute per user |
| **Document Management** | Upload, list, and delete documents easily |

---

## Project Structure

```
ragfinalboss/
├── app/
│   ├── main.py              # Starts the server, connects all pieces
│   ├── config.py             # All settings in one place
│   ├── models/
│   │   └── schemas.py        # Data shapes (what goes in and out of the API)
│   ├── ingestion/
│   │   ├── parsers.py        # Reads PDFs, Word docs, text files
│   │   ├── chunking.py       # Splits text into smart pieces
│   │   ├── metadata.py       # Extracts info about documents
│   │   └── pipeline.py       # Runs the full upload process
│   ├── indexing/
│   │   ├── embeddings.py     # Converts text to numbers (vectors)
│   │   └── vector_store.py   # Stores and searches vectors (ChromaDB)
│   ├── retrieval/
│   │   ├── retriever.py      # The 3-stage search engine
│   │   ├── reranker.py       # Re-scores results for better accuracy
│   │   └── filters.py        # Narrows results by document type, date, etc.
│   ├── reasoning/
│   │   ├── generator.py      # Uses AI to write answers from context
│   │   └── prompts.py        # Instructions given to the AI model
│   ├── api/
│   │   ├── routes.py         # All API endpoints (URLs you can call)
│   │   └── middleware.py      # Rate limiting and request logging
│   ├── speech/
│   │   └── transcriber.py    # Converts voice to text (Whisper)
│   └── utils/
│       └── helpers.py        # Small helper functions
├── data/
│   ├── documents/            # Uploaded files are saved here
│   └── vectordb/             # Vector database files are stored here
├── requirements.txt          # Python packages needed
├── .env.example              # Template for your settings
└── README.md                 # This file
```

---

## Setup Guide (Step by Step)

### Step 1: Make Sure You Have Python

You need Python 3.10 or newer. Check by running:

```bash
python --version
```

If you don't have it, download it from [python.org](https://www.python.org/downloads/).

### Step 2: Create a Virtual Environment

A virtual environment keeps this project's packages separate from your other projects:

```bash
# Create the virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal line.

### Step 3: Install the Required Packages

```bash
pip install -r requirements.txt
```

This will download and install everything the system needs. It might take a few minutes because some packages (like PyTorch and sentence-transformers) are large.

### Step 4: Set Up Your API Key

Copy the example environment file and add your OpenAI key:

```bash
# Windows
copy .env.example .env

# Mac/Linux
cp .env.example .env
```

Then open the `.env` file and replace `sk-your-api-key-here` with your actual OpenAI API key. You can get one from [platform.openai.com/api-keys](https://platform.openai.com/api-keys).

### Step 5: Start the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

You should see:
```
All systems ready! Server is accepting requests.
```

The first time you start it, it will download the embedding and reranker models (about 100MB total). This only happens once.

### Step 6: Open the API Docs

Go to [http://localhost:8000/docs](http://localhost:8000/docs) in your browser. You'll see an interactive page where you can try every endpoint.

---

## How to Use the API

### Upload a Document

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@your_document.pdf"
```

Or use the `/docs` page — click "POST /api/v1/ingest", click "Try it out", choose your file, and click "Execute".

### Ask a Question (Text)

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the maximum operating temperature?", "top_k": 5}'
```

### Ask a Question (Streaming)

```bash
curl -X POST http://localhost:8000/api/v1/query/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the safety requirements?", "stream": true}'
```

### Search with an Image

```bash
curl -X POST http://localhost:8000/api/v1/query/image \
  -F "image=@photo_of_page.jpg"
```

### Search with Voice

```bash
curl -X POST http://localhost:8000/api/v1/query/speech \
  -F "audio=@my_question.mp3"
```

### Search with a Document

```bash
curl -X POST http://localhost:8000/api/v1/query/document \
  -F "document=@questions.pdf"
```

### List All Documents

```bash
curl http://localhost:8000/api/v1/documents
```

### Delete a Document

```bash
curl -X DELETE http://localhost:8000/api/v1/documents/my_file.pdf
```

---

## Using Python Instead of curl

```python
import requests

# Upload a document
with open("manual.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/ingest",
        files={"file": f}
    )
print(response.json())

# Ask a question
response = requests.post(
    "http://localhost:8000/api/v1/query",
    json={"query": "What does chapter 3 cover?", "top_k": 5}
)
data = response.json()
print("Answer:", data["answer"])
print("Sources:", [s["source_file"] for s in data["sources"]])
```

---

## How the Search Works (The 3 Stages)

```
User Question
      │
      ▼
┌─────────────────────┐
│  Stage 1: VECTOR    │   Fast but rough — finds top 20 similar chunks
│  SEARCH (broad)     │   using number-based similarity
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Stage 2: METADATA  │   Filters by document type, date, source file
│  FILTERING          │   (if the user specified any filters)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Stage 3: RERANKING │   Smart but slower — a cross-encoder model reads
│  (precise)          │   the question + each chunk together and picks
│                     │   the top 5 most relevant results
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  ANSWER GENERATION  │   GPT-4o-mini reads the top chunks and writes
│                     │   a clear answer with source citations
└─────────────────────┘
```

---

## Key Technologies Used

| Technology | What It Does | Runs Locally? |
|---|---|---|
| **FastAPI** | The web framework that handles HTTP requests | Yes |
| **ChromaDB** | Stores document vectors and does similarity search | Yes |
| **Sentence Transformers** | Converts text to embedding vectors | Yes (free) |
| **Cross-Encoder** | Reranks search results for accuracy | Yes (free) |
| **OpenAI GPT-4o-mini** | Generates human-readable answers | No (needs API key) |
| **OpenAI Whisper** | Converts speech to text | No (needs API key) |
| **pdfplumber** | Reads text from PDF files | Yes |
| **python-docx** | Reads text from Word documents | Yes |

---

## Settings You Can Change

All settings are in the `.env` file:

| Setting | Default | What It Does |
|---|---|---|
| `OPENAI_API_KEY` | (none) | Your OpenAI key — **required** for answers |
| `LLM_MODEL` | gpt-4o-mini | AI model for answers (gpt-4o is better but costs more) |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Model that converts text to numbers |
| `CHUNK_SIZE` | 512 | Max size of each text chunk (in tokens) |
| `CHUNK_OVERLAP` | 50 | How much chunks overlap (prevents losing info at boundaries) |
| `TOP_K_RETRIEVAL` | 20 | How many chunks the vector search fetches |
| `TOP_K_RERANK` | 5 | How many chunks survive reranking |
| `RATE_LIMIT_PER_MINUTE` | 30 | Max requests per user per minute |
| `MAX_FILE_SIZE_MB` | 50 | Largest file size you can upload |

---

## Troubleshooting

**"OPENAI_API_KEY is not set"**
→ Make sure you created a `.env` file (copied from `.env.example`) and added your real API key.

**"No module named 'sentence_transformers'"**
→ Run `pip install -r requirements.txt` again. Make sure your virtual environment is activated.

**First startup is slow**
→ That's normal. It downloads AI models the first time (~100MB). They're cached after that.

**"Rate limit exceeded"**
→ You're making more than 30 requests per minute. Wait a moment and try again. You can increase the limit in `.env`.

**"No relevant information found"**
→ Make sure you've uploaded documents first using the `/api/v1/ingest` endpoint.

---

## API Summary

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome page |
| GET | `/health` | System health check |
| GET | `/docs` | Interactive API documentation |
| POST | `/api/v1/ingest` | Upload a document to the knowledge base |
| POST | `/api/v1/query` | Ask a question (text) |
| POST | `/api/v1/query/stream` | Ask a question with streaming answer |
| POST | `/api/v1/query/image` | Ask a question using an image |
| POST | `/api/v1/query/document` | Ask a question using a document |
| POST | `/api/v1/query/speech` | Ask a question using voice/audio |
| GET | `/api/v1/documents` | List all uploaded documents |
| DELETE | `/api/v1/documents/{name}` | Remove a document |

---

## License

This project is proprietary. All rights reserved.
