# Local Resume Filtering RAG Pipeline

A lightweight, local-first Retrieval-Augmented Generation (RAG) system built in Python for screening and filtering candidate resumes (`.NET`, `QA`, `Java`, `AI Engineer`, etc.) from a local folder using **Ollama**, **NumPy**, and external JSON file stores.

---

## Features

- **100% Local Execution:** Uses local Ollama models (`nomic-embed-text` for embeddings and `llama3.2` for candidate evaluation) with zero external API calls.
- **Persistent JSON File Stores:** Saves extracted text chunks (`data/chunks.json`) and embedding vectors (`data/chunk_embeddings.json`) to disk so you do not need to re-index resumes on every run.
- **Incremental Folder Sync:** Automatically detects newly added PDFs to embed and removes records for deleted PDFs.
- **Fast Vectorized RAM Search:** Pre-normalizes vectors into a 2D NumPy `float32` matrix for instant cosine similarity scoring via matrix-vector dot products.
- **Candidate-Level Grouping:** Keeps chunk metadata tied to each PDF filename so skills from different resumes are never mixed.
- **Structured JSON Shortlist Export:** Enforces JSON output from the LLM and appends timestamped screening results to `data/shortlisted_results.json`.

---

## Project Structure

```text
project_folder/
├── resume_file_store_rag.py        # Main Python RAG script
├── resume_filter_rag.md            # Project documentation
└── data/                           # Auto-generated external file stores
    ├── chunks.json                 # Chunk ID, source PDF filename, and text
    ├── chunk_embeddings.json       # Chunk ID, source PDF filename, and float vectors
    └── shortlisted_results.json    # Saved screening queries and shortlisted candidates
```

---

## Prerequisites

1. **Install Ollama** on your system and pull the required local models:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

2. **Install Python dependencies:**
   ```bash
   pip install ollama pypdf numpy
   ```

---

## Complete Source Code (`resume_file_store_rag.py`)

```python
import json
import os
from collections import defaultdict
from datetime import datetime
import numpy as np
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"

# External file stores inside 'data/'
DATA_DIR = "data"
CHUNKS_FILE = os.path.join(DATA_DIR, "chunks.json")
EMBEDDINGS_FILE = os.path.join(DATA_DIR, "chunk_embeddings.json")
RESULTS_FILE = os.path.join(DATA_DIR, "shortlisted_results.json")


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_json_file(filepath, default):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json_file(filepath, data, indent=None):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def sync_and_index_folder(folder_path, chunk_size=1000, overlap=150):
    """Incrementally indexes only NEW PDFs and removes deleted ones from disk stores."""
    ensure_data_dir()

    existing_chunks = load_json_file(CHUNKS_FILE, [])
    existing_embeddings = load_json_file(EMBEDDINGS_FILE, [])

    current_pdfs = {
        f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")
    }
    indexed_pdfs = {item["filename"] for item in existing_chunks}

    # 1. Remove records for PDFs that were deleted from the folder
    removed_pdfs = indexed_pdfs - current_pdfs
    if removed_pdfs:
        print(f"Removing {len(removed_pdfs)} deleted profile(s) from store...")
        existing_chunks = [c for c in existing_chunks if c["filename"] not in removed_pdfs]
        existing_embeddings = [e for e in existing_embeddings if e["filename"] not in removed_pdfs]

    # 2. Identify only newly added PDFs
    new_pdfs = sorted(current_pdfs - indexed_pdfs)
    if not new_pdfs and not removed_pdfs:
        print("All resumes in folder are already up to date.\n")
        return True

    next_id = max((item["id"] for item in existing_chunks), default=-1) + 1

    if new_pdfs:
        print(f"Found {len(new_pdfs)} new resume(s) to index: {', '.join(new_pdfs)}")
        for filename in new_pdfs:
            filepath = os.path.join(folder_path, filename)
            reader = PdfReader(filepath)
            full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

            start = 0
            while start < len(full_text):
                end = start + chunk_size
                text = full_text[start:end].strip()
                if text:
                    existing_chunks.append({
                        "id": next_id,
                        "filename": filename,
                        "text": text,
                    })

                    res = ollama.embed(model=EMBED_MODEL, input=text)
                    existing_embeddings.append({
                        "id": next_id,
                        "filename": filename,
                        "embedding": res["embeddings"][0],
                    })
                    next_id += 1
                start += chunk_size - overlap

    # 3. Persist updated JSON files to data/
    save_json_file(CHUNKS_FILE, existing_chunks, indent=2)
    save_json_file(EMBEDDINGS_FILE, existing_embeddings)
    print(f"Sync complete! Total chunks in store: {len(existing_chunks)}\n")
    return len(existing_chunks) > 0


def load_stores_into_ram():
    """Loads chunks and normalized NumPy embedding matrix into RAM for fast search."""
    chunks_list = load_json_file(CHUNKS_FILE, [])
    embeddings_list = load_json_file(EMBEDDINGS_FILE, [])

    chunk_map = {item["id"]: item for item in chunks_list}

    metadata = []  # [(filename, text), ...]
    vectors = []

    for emb_item in embeddings_list:
        cid = emb_item["id"]
        if cid in chunk_map:
            metadata.append((emb_item["filename"], chunk_map[cid]["text"]))
            vectors.append(emb_item["embedding"])

    if not vectors:
        return [], np.array([])

    # Pre-normalize matrix rows so cosine similarity becomes a fast dot product
    matrix = np.array(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    normalized_matrix = matrix / norms

    print(f"Loaded {len(metadata)} chunks into RAM (NumPy matrix shape: {normalized_matrix.shape}).\n")
    return metadata, normalized_matrix


def retrieve_top_candidates(metadata, norm_matrix, skill_query, top_chunks=12, top_candidates=4):
    """Vectorized NumPy cosine similarity search in RAM grouped by candidate file."""
    query_vec = np.array(
        ollama.embed(model=EMBED_MODEL, input=skill_query)["embeddings"][0],
        dtype=np.float32,
    )
    query_norm = query_vec / (np.linalg.norm(query_vec) or 1e-10)

    # Single matrix-vector multiplication for all resume chunks
    scores = norm_matrix @ query_norm
    top_indices = np.argsort(scores)[::-1][:top_chunks]

    candidate_profiles = defaultdict(list)
    candidate_best_score = {}

    for idx in top_indices:
        filename, text = metadata[idx]
        score = float(scores[idx])
        candidate_profiles[filename].append(text)
        if filename not in candidate_best_score:
            candidate_best_score[filename] = score

    ranked_files = sorted(
        candidate_profiles.keys(),
        key=lambda f: candidate_best_score[f],
        reverse=True,
    )[:top_candidates]

    return {
        f: {
            "score": round(candidate_best_score[f], 4),
            "excerpts": "\n...\n".join(candidate_profiles[f]),
        }
        for f in ranked_files
    }


def filter_and_export_profiles(metadata, norm_matrix, skill_requirement):
    """Filters retrieved candidates via local LLM and exports shortlist to JSON."""
    matched_candidates = retrieve_top_candidates(metadata, norm_matrix, skill_requirement)

    if not matched_candidates:
        return "No matching profiles found."

    formatted_context = ""
    for filename, data in matched_candidates.items():
        formatted_context += f"=== PROFILE FILE: {filename} ===\n{data['excerpts']}\n\n"

    prompt = (
        "You are a technical recruiter screening candidate resumes.\n"
        "Evaluate the candidate profiles below against the Required Skill Set.\n"
        "Rules:\n"
        "1. Only include candidates who genuinely match the required role/skills.\n"
        "2. Return ONLY a valid JSON array of objects with keys: "
        '"filename", "role_fit", "matching_skills", "experience_summary".\n'
        "3. If no candidates match, return an empty JSON array: []\n"
        "4. Do NOT invent skills not present in the excerpts.\n\n"
        f"Required Skill Set: {skill_requirement}\n\n"
        f"Candidate Profiles:\n{formatted_context}"
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",  # Enforces structured JSON output from Ollama
    )

    raw_output = response["message"]["content"]
    try:
        parsed = json.loads(raw_output)
        shortlisted = parsed if isinstance(parsed, list) else next(iter(parsed.values()), [])
    except json.JSONDecodeError:
        shortlisted = []

    # Save query and shortlisted results to data/shortlisted_results.json
    history = load_json_file(RESULTS_FILE, [])
    history.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "required_skills": skill_requirement,
        "shortlisted_candidates": shortlisted,
    })
    save_json_file(RESULTS_FILE, history, indent=2)

    return json.dumps(shortlisted, indent=2)


if __name__ == "__main__":
    # 1. Ask for resume folder and sync incrementally with data/ stores
    while True:
        folder = input("Enter folder path containing resume PDFs: ").strip().strip('"').strip("'")
        if os.path.isdir(folder):
            break
        print("Invalid folder path. Please try again.\n")

    if not sync_and_index_folder(folder):
        print("No valid PDF resumes found.")
        exit()

    # 2. Load JSON stores into NumPy RAM structures
    ram_metadata, ram_matrix = load_stores_into_ram()

    # 3. Interactive screening loop
    while True:
        skills = input("Enter required skills/role to filter (or 'exit'): ").strip()
        if skills.lower() in ("exit", "quit"):
            break
        if skills:
            print("\n--- Shortlisted Candidates (Saved to data/shortlisted_results.json) ---\n")
            print(filter_and_export_profiles(ram_metadata, ram_matrix, skills))
            print("\n---------------------------------------------------------------------\n")
```

---

## How It Works

1. **Incremental Indexing (`sync_and_index_folder`):**
   - Compares PDF filenames in your target directory against `data/chunks.json`.
   - Embeds only newly added resumes and purges deleted ones, saving updated JSON stores to `data/`.
2. **In-Memory Loading (`load_stores_into_ram`):**
   - Reads `chunks.json` and `chunk_embeddings.json` into RAM and normalizes all embedding vectors into a NumPy `float32` matrix.
3. **Candidate Retrieval (`retrieve_top_candidates`):**
   - Embeds your required skill prompt, computes cosine similarity across all chunks via `norm_matrix @ query_norm`, and groups top excerpts by candidate filename.
4. **LLM Screening & Export (`filter_and_export_profiles`):**
   - Prompts `llama3.2` in strict JSON mode to verify candidate fit without hallucinating skills, prints the shortlist, and appends the result to `data/shortlisted_results.json`.

---

## Usage Example

1. Run the script:
   ```bash
   python resume_file_store_rag.py
   ```
2. Provide the path to your resume folder when prompted:
   ```text
   Enter folder path containing resume PDFs: C:\resumes
   ```
3. Enter role or skill requirements to filter candidates:
   ```text
   Enter required skills/role to filter (or 'exit'): Senior .NET developer with C#, .NET Core, Azure, and SQL Server
   ```
