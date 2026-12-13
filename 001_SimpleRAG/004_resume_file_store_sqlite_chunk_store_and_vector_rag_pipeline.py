import json
import os
import sqlite3
from collections import defaultdict
from datetime import datetime
import numpy as np
import ollama
from pypdf import PdfReader
from pathlib import Path

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem
DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = os.path.join(DATA_DIR, "chunks.db")

EMBEDDINGS_NPY = os.path.join(DATA_DIR, "embeddings.npy")
RESULTS_FILE = os.path.join(DATA_DIR, "shortlisted_results.json")


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def init_db(conn):
    """Creates the chunks table if it does not already exist."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            row_idx INTEGER PRIMARY KEY,
            filename TEXT NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_filename ON chunks(filename)")
    conn.commit()


def load_json_file(filepath, default):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json_file(filepath, data, indent=None):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def normalize_rows_in_place(matrix):
    """Normalizes 2D float array rows in place without allocating a second matrix."""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    matrix /= norms
    return matrix


def load_existing_matrix():
    """Loads existing normalized embeddings into a writable float32 array for updates."""
    if not os.path.exists(EMBEDDINGS_NPY):
        return np.empty((0, 0), dtype=np.float32)
    mmap_arr = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    return np.array(mmap_arr, dtype=np.float32, copy=True)


def sync_and_index_folder(folder_path, chunk_size=1000, overlap=150):
    """Incrementally indexes NEW PDFs and removes deleted ones using SQLite + .npy."""
    ensure_data_dir()

    current_pdfs = {
        f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")
    }

    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)

        indexed_pdfs = {
            row[0] for row in conn.execute("SELECT DISTINCT filename FROM chunks").fetchall()
        }
        removed_pdfs = indexed_pdfs - current_pdfs
        new_pdfs = sorted(current_pdfs - indexed_pdfs)

        total_rows = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if not new_pdfs and not removed_pdfs:
            if total_rows > 0 and os.path.exists(EMBEDDINGS_NPY):
                print("All resumes in folder are already up to date.\n")
                return True
            print("No chunks indexed yet.\n")
            return False

        matrix = load_existing_matrix()

        # 1. Remove deleted PDFs from SQLite and drop matching rows from .npy
        if removed_pdfs:
            print(f"Removing {len(removed_pdfs)} deleted profile(s) from store...")
            placeholders = ",".join("?" for _ in removed_pdfs)
            deleted_indices = {
                row[0]
                for row in conn.execute(
                    f"SELECT row_idx FROM chunks WHERE filename IN ({placeholders})",
                    tuple(removed_pdfs),
                ).fetchall()
            }
            conn.execute(
                f"DELETE FROM chunks WHERE filename IN ({placeholders})",
                tuple(removed_pdfs),
            )

            all_remaining = [
                row[0]
                for row in conn.execute("SELECT row_idx FROM chunks ORDER BY row_idx ASC").fetchall()
            ]
            if matrix.size > 0 and deleted_indices:
                matrix = (
                    matrix[all_remaining]
                    if all_remaining
                    else np.empty((0, matrix.shape[1]), dtype=np.float32)
                )

            # Re-compact row_idx to 0..M-1 so SQLite primary keys match .npy rows
            for new_idx, old_idx in enumerate(all_remaining):
                conn.execute(
                    "UPDATE chunks SET row_idx = ? WHERE row_idx = ?",
                    (new_idx, old_idx),
                )
            conn.commit()

        # 2. Extract and embed only newly added PDFs
        new_rows = []
        new_vectors = []
        next_row_idx = conn.execute("SELECT COALESCE(MAX(row_idx) + 1, 0) FROM chunks").fetchone()[0]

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
                        res = ollama.embed(model=EMBED_MODEL, input=text)
                        vec = np.asarray(res["embeddings"][0], dtype=np.float32)
                        norm = np.linalg.norm(vec)
                        if norm > 0:
                            vec /= norm
                        new_vectors.append(vec)
                        new_rows.append((next_row_idx, filename, text))
                        next_row_idx += 1
                    start += chunk_size - overlap

            if new_rows:
                conn.executemany(
                    "INSERT INTO chunks (row_idx, filename, text) VALUES (?, ?, ?)",
                    new_rows,
                )
                conn.commit()

        # 3. Append new vectors and persist .npy matrix
        if new_vectors:
            new_block = np.vstack(new_vectors).astype(np.float32, copy=False)
            if matrix.size == 0:
                matrix = new_block
            else:
                if matrix.ndim == 1 or matrix.shape[1] != new_block.shape[1]:
                    matrix = np.empty((0, new_block.shape[1]), dtype=np.float32)
                matrix = np.vstack([matrix, new_block])

        normalize_rows_in_place(matrix)
        np.save(EMBEDDINGS_NPY, matrix)

        final_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        print(f"Sync complete! Total chunks in store: {final_count}\n")
        return final_count > 0


def load_search_index():
    """Memory-maps normalized embeddings from disk and loads pointers from SQLite."""
    if not os.path.exists(DB_FILE) or not os.path.exists(EMBEDDINGS_NPY):
        return [], np.empty((0, 0), dtype=np.float32)

    with sqlite3.connect(DB_FILE) as conn:
        pointers = conn.execute(
            "SELECT row_idx, filename FROM chunks ORDER BY row_idx ASC"
        ).fetchall()

    if not pointers:
        return [], np.empty((0, 0), dtype=np.float32)

    mmap_matrix = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    if mmap_matrix.shape[0] != len(pointers):
        raise ValueError("Mismatch between SQLite chunks count and embeddings.npy row count.")

    print(f"Memory-mapped {len(pointers)} vectors (shape: {mmap_matrix.shape}).\n")
    return pointers, mmap_matrix


def fetch_chunk_texts_by_indices(indices):
    """Fetches chunk texts directly by primary key from SQLite for matched rows."""
    if not indices or not os.path.exists(DB_FILE):
        return {}
    unique_indices = [int(i) for i in set(indices)]
    placeholders = ",".join("?" for _ in unique_indices)
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            f"SELECT row_idx, text FROM chunks WHERE row_idx IN ({placeholders})",
            tuple(unique_indices),
        ).fetchall()
    return {row_idx: text for row_idx, text in rows}


def retrieve_top_candidates(pointers, mmap_matrix, skill_query, top_chunks=12, top_candidates=4):
    """Computes cosine similarity via mmap dot product and fetches text from SQLite."""
    if not pointers or mmap_matrix.size == 0:
        return {}

    query_vec = np.asarray(
        ollama.embed(model=EMBED_MODEL, input=skill_query)["embeddings"][0],
        dtype=np.float32,
    )
    query_norm = np.linalg.norm(query_vec)
    if query_norm > 0:
        query_vec /= query_norm

    scores = mmap_matrix @ query_vec
    k = min(top_chunks, len(scores))
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    texts_by_idx = fetch_chunk_texts_by_indices(top_indices.tolist())

    candidate_profiles = defaultdict(list)
    candidate_best_score = {}

    for idx in top_indices:
        row_idx = int(idx)
        _, filename = pointers[row_idx]
        text = texts_by_idx.get(row_idx, "")
        if not text:
            continue
        score = float(scores[row_idx])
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


def filter_and_export_profiles(pointers, mmap_matrix, skill_requirement):
    """Filters retrieved candidates via local LLM and exports shortlist to JSON."""
    matched_candidates = retrieve_top_candidates(pointers, mmap_matrix, skill_requirement)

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
        format="json",
    )

    raw_output = response["message"]["content"]
    try:
        parsed = json.loads(raw_output)
        shortlisted = parsed if isinstance(parsed, list) else next(iter(parsed.values()), [])
    except json.JSONDecodeError:
        shortlisted = []

    history = load_json_file(RESULTS_FILE, [])
    history.append({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "required_skills": skill_requirement,
        "shortlisted_candidates": shortlisted,
    })
    save_json_file(RESULTS_FILE, history, indent=2)

    return json.dumps(shortlisted, indent=2)


if __name__ == "__main__":
    while True:
        folder = input("Enter folder path containing resume PDFs: ").strip().strip('"').strip("'")
        if os.path.isdir(folder):
            break
        print("Invalid folder path. Please try again.\n")

    if not sync_and_index_folder(folder):
        print("No valid PDF resumes found.")
        exit()

    index_pointers, mapped_embeddings = load_search_index()

    while True:
        skills = input("Enter required skills/role to filter (or 'exit'): ").strip()
        if skills.lower() in ("exit", "quit"):
            break
        if skills:
            print("\n--- Shortlisted Candidates (Saved to shortlisted_results.json) ---\n")
            print(filter_and_export_profiles(index_pointers, mapped_embeddings, skills))
            print("\n---------------------------------------------------------------------\n")