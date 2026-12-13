import math
import ollama
from pypdf import PdfReader
from pathlib import Path
import os

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
PDF_PATH = PARENT_DIR / "files" / "NAG.pdf" # Replace with your PDF file path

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
