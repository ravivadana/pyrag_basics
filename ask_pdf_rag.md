# Local PDF Question-Answering System (RAG with Ollama & `pypdf`)

A local **Retrieval-Augmented Generation (RAG)** Python script that extracts text from a PDF file, splits it into overlapping chunks, computes vector embeddings locally via [Ollama](https://ollama.com/), stores vectors in RAM, and answers questions in the terminal using only retrieved document context.

---

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [How to Run](#how-to-run)
- [Code Explanation](#code-explanation)
- [Limitations & Troubleshooting](#limitations--troubleshooting)

---a# Local PDF Question-Answering System (RAG with Ollama & `pypdf`)

A complete, self-contained **Retrieval-Augmented Generation (RAG)** Python project that extracts text from a PDF file, splits it into overlapping chunks, computes vector embeddings locally via [Ollama](https://ollama.com/), stores vectors in memory, and runs an interactive terminal question-and-answering loop grounded strictly in the PDF's contents.

---

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Complete Python Code (`ask_pdf.py`)](#complete-python-code-ask_pdfpy)
- [Configuration](#configuration)
- [How to Run](#how-to-run)
- [Code Explanation](#code-explanation)
- [Limitations & Troubleshooting](#limitations--troubleshooting)

---

## Features

- **100% Local Inference:** Uses Ollama for both embeddings (`nomic-embed-text`) and chat responses (`llama3.2`) with zero external API keys or cloud dependencies.
- **Overlapping Text Chunking:** Splits extracted PDF text into configurable character windows (`800` characters by default with `150` characters of overlap) to preserve context across chunk boundaries.
- **In-Memory Cosine Similarity Retrieval:** Computes embeddings in RAM and ranks chunks using pure-Python cosine similarity to return the `top_k` (`3` by default) closest excerpts.
- **Grounded Prompting:** Instructs the chat model to answer using only the retrieved PDF excerpts and state clearly when the answer is not present.
- **Interactive CLI Loop:** Allows continuous terminal Q&A until you type `exit` or `quit`.

---

## Prerequisites

1. **Python:** Python 3.9 or higher (Python 3.10+ recommended) installed on your system.
2. **Ollama:** Install Ollama from [ollama.com](https://ollama.com/) and ensure the local server is running (default address: `http://localhost:11434`).
3. **Local Ollama Models:** Pull both the embedding model and chat model before running the script:

   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

4. **A Text-Based PDF:** A `.pdf` file stored locally on your machine with extractable text.

---

## Installation

1. **Create and enter your project directory:**

   ```bash
   mkdir pdf-qa-ollama
   cd pdf-qa-ollama
   ```

2. **(Recommended) Create and activate a virtual environment:**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install required Python dependencies:**

   ```bash
   pip install ollama pypdf
   ```

   *(If your PDF uses AES encryption and requires a password, also install `pip install "pypdf[crypto]"`.)*

---

## Project Structure

```text
pdf-qa-ollama/
├── ask_pdf.py      # Main Python script
└── README.md       # Complete project documentation & source reference
```

---

## Complete Python Code (`ask_pdf.py`)

Save the following code as `ask_pdf.py` in your project directory:

```python
import math
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
PDF_PATH = r"C:\Users\xintheone\Downloads\your_document.pdf"  # Replace with your local PDF file path

# In-memory vector store: [(chunk_text, embedding_vector), ...]
VECTOR_STORE = []


def load_and_chunk_pdf(pdf_path, chunk_size=800, overlap=150):
    """Extracts text from a PDF and splits it into overlapping chunks in RAM."""
    reader = PdfReader(pdf_path)
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    chunks = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunks.append(full_text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def index_chunks(chunks):
    """Generates embeddings for each chunk and stores them in memory."""
    print(f"Indexing {len(chunks)} chunks into RAM...")
    for chunk in chunks:
        res = ollama.embed(model=EMBED_MODEL, input=chunk)
        VECTOR_STORE.append((chunk, res["embeddings"][0]))
    print("Indexing complete.\n")


def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return dot / (norm1 * norm2)


def retrieve(query, top_k=3):
    """Finds the top-k most relevant PDF chunks from RAM."""
    query_vec = ollama.embed(model=EMBED_MODEL, input=query)["embeddings"][0]
    scored = [
        (cosine_similarity(query_vec, doc_vec), text)
        for text, doc_vec in VECTOR_STORE
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in scored[:top_k]]


def ask_pdf(query):
    """Retrieves context from the PDF and generates an answer locally."""
    top_chunks = retrieve(query)
    context = "\n\n---\n\n".join(top_chunks)

    prompt = (
        "Answer the question using ONLY the PDF excerpts below. "
        "If the answer is not in the excerpts, say you don't know.\n\n"
        f"PDF Context:\n{context}\n\n"
        f"Question: {query}"
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


if __name__ == "__main__":
    # 1. Load PDF and index into memory
    chunks = load_and_chunk_pdf(PDF_PATH)
    index_chunks(chunks)

    # 2. Interactive Q&A loop in terminal
    while True:
        question = input("Ask a question about the PDF (or 'exit'): ")
        if question.lower() in ("exit", "quit"):
            break
        print("\nAnswer:", ask_pdf(question), "\n")
```

---

## Configuration

Before running `ask_pdf.py`, update these top-level constants at the beginning of the file:

```python
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
PDF_PATH = r"C:\Users\xintheone\Downloads\your_document.pdf"
```

- **`EMBED_MODEL`:** The Ollama embedding model used to convert text chunks and questions into numeric vectors.
- **`CHAT_MODEL`:** The Ollama chat model used to generate answers based on retrieved chunks.
- **`PDF_PATH`:** Must be a **local filesystem path** (for example, `r"C:\Users\...\document.pdf"` on Windows or `"/Users/name/documents/document.pdf"` on macOS/Linux), **not** a `file:///` URI. Use a raw string (`r"..."`) on Windows so backslashes (`\`) are preserved properly.

---

## How to Run

1. **Verify Ollama is running and your models are installed:**

   ```bash
   ollama list
   ```

   Ensure `nomic-embed-text` and `llama3.2` are listed.

2. **Run the script from the terminal:**

   ```bash
   python ask_pdf.py
   ```

3. **Wait for indexing to finish:**
   The script loads the PDF, chunks the text, and computes embeddings in RAM:

   ```text
   Indexing <N> chunks into RAM...
   Indexing complete.
   ```

4. **Ask questions in the terminal:**

   ```text
   Ask a question about the PDF (or 'exit'): Summarize the key skills and experience in this document.

   Answer: ...
   ```

5. **Exit the session:**
   Type `exit` or `quit` and press **Enter**.

---

## Code Explanation

### 1. Imports & In-Memory Store
- `math`: Supplies `math.sqrt` to calculate vector magnitudes (L2 norms) during cosine similarity scoring.
- `ollama`: Official Python SDK for calling the local Ollama API (`ollama.embed` and `ollama.chat`).
- `pypdf.PdfReader`: Loads a PDF file and extracts text from its pages.
- `VECTOR_STORE`: A list held in RAM where each entry is a `(chunk_text, embedding_vector)` tuple for the current session.

### 2. `load_and_chunk_pdf(pdf_path, chunk_size=800, overlap=150)`
- Opens the PDF with `PdfReader(pdf_path)` and joins text from all pages (`page.extract_text() or ""`) into a single string separated by newlines.
- Steps through `full_text` using a window of `chunk_size` (`800` characters), advancing `start` by `chunk_size - overlap` (`650` characters) on each iteration.
- Strips extra whitespace and discards empty chunks before returning the list.

### 3. `index_chunks(chunks)`
- Loops through every text chunk and requests its vector representation via `ollama.embed(model=EMBED_MODEL, input=chunk)`.
- Reads `res["embeddings"][0]` and appends `(chunk, embedding)` to `VECTOR_STORE`.

### 4. `cosine_similarity(v1, v2)`
- Computes the cosine similarity between two numeric vectors:

  $$\text{similarity}(v_1, v_2) = \frac{v_1 \cdot v_2}{\|v_1\|_2 \, \|v_2\|_2}$$

- Higher values (closer to `1.0`) indicate closer semantic alignment between the query vector and a chunk vector.

### 5. `retrieve(query, top_k=3)`
- Embeds the incoming `query` using the same `EMBED_MODEL` (`nomic-embed-text`) so query and document vectors share the same embedding space.
- Computes `cosine_similarity(query_vec, doc_vec)` for every stored chunk in `VECTOR_STORE`.
- Sorts results by similarity score in descending order and returns the `top_k` (`3`) highest-scoring text chunks.

### 6. `ask_pdf(query)`
- Calls `retrieve(query)` and joins the selected chunks with `\n\n---\n\n`.
- Builds a prompt instructing the model to answer **only** using the supplied PDF excerpts and say `"I don't know"` (or equivalent) if the information is not found there.
- Sends the prompt to `ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}])` and returns the assistant's reply text.

### 7. Main Execution Block (`if __name__ == "__main__":`)
- Extracts and indexes chunks once at startup, then starts an interactive `while True` prompt loop until the user enters `exit` or `quit`.

---

## Limitations & Troubleshooting

- **Ollama connection error:** Confirm Ollama is running locally on `http://localhost:11434` (launch the Ollama desktop app or run `ollama serve`).
- **Model not found:** Run `ollama pull nomic-embed-text` and `ollama pull llama3.2` if either model has not been downloaded yet.
- **Invalid path / File not found:** Verify `PDF_PATH` uses a standard filesystem path rather than a `file:///` URI and points to an existing `.pdf` file.
- **Scanned PDFs with no extracted text:** `page.extract_text()` reads embedded text layers; scanned image PDFs require OCR (such as `pytesseract` or `ocrmypdf`) before text chunking.
- **Non-persistent memory:** Because `VECTOR_STORE` resides in RAM, restarting the script re-indexes the PDF from scratch.

## Features

- **Local-First Execution:** Runs embeddings (`nomic-embed-text`) and chat generation (`llama3.2`) locally through Ollama with no external API keys required.
- **Context-Preserving Chunking:** Divides extracted PDF text into overlapping character windows (`800` characters with `150` characters of overlap) so sentences near chunk edges are less likely to lose context.
- **In-Memory Semantic Search:** Embeds chunks and user queries, then ranks chunks using pure-Python cosine similarity to select the `top_k` (`3`) closest matches.
- **Grounded Prompting:** Constrains the language model to answer strictly from the retrieved PDF excerpts and decline when information is absent.
- **Interactive CLI Loop:** Supports continuous terminal Q&A until you type `exit` or `quit`.

---

## Prerequisites

1. **Python:** Python 3.9 or higher (Python 3.10+ recommended) installed on your machine.
2. **Ollama Desktop / Daemon:** Install Ollama from [ollama.com](https://ollama.com/) and ensure the local server is running (default: `http://localhost:11434`).
3. **Local Models:** Download both the embedding model and chat model before running the script:

   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2