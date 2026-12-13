import json
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "shortlisted_results.json"
CHAT_HISTORY_FILE = DATA_DIR / "chat_history.json"

SYSTEM_PROMPT = (
    "You are a technical recruiter screening candidate resumes in a multi-turn conversation. "
    "Ground all facts strictly in the provided Candidate Profiles and prior conversation turns. "
    "Do NOT invent skills, years of experience, or employers that are not in the excerpts. "
    "When answering follow-up questions, refer to the candidates already discussed unless new profiles are provided."
)


def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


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


def load_json_file(filepath: Path, default):
    if filepath.is_file():
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json_file(filepath: Path, data, indent=2):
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
    if not EMBEDDINGS_NPY.is_file():
        return np.empty((0, 0), dtype=np.float32)
    mmap_arr = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    return np.array(mmap_arr, dtype=np.float32, copy=True)


def sync_and_index_folder(folder_path: Path, chunk_size=1000, overlap=150):
    """Incrementally indexes NEW PDFs and removes deleted ones using SQLite + .npy."""
    ensure_data_dir()

    current_pdfs = {
        f.name for f in folder_path.iterdir() if f.is_file() and f.suffix.lower() == ".pdf"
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
            if total_rows > 0 and EMBEDDINGS_NPY.is_file():
                print("All resumes in folder are already up to date.\n")
                return True
            print("No chunks indexed yet.\n")
            return False

        matrix = load_existing_matrix()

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

            for new_idx, old_idx in enumerate(all_remaining):
                conn.execute(
                    "UPDATE chunks SET row_idx = ? WHERE row_idx = ?",
                    (new_idx, old_idx),
                )
            conn.commit()

        new_rows = []
        new_vectors = []
        next_row_idx = conn.execute("SELECT COALESCE(MAX(row_idx) + 1, 0) FROM chunks").fetchone()[0]

        if new_pdfs:
            print(f"Found {len(new_pdfs)} new resume(s) to index: {', '.join(new_pdfs)}")
            for filename in new_pdfs:
                filepath = folder_path / filename
                reader = PdfReader(str(filepath))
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
    if not DB_FILE.is_file() or not EMBEDDINGS_NPY.is_file():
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
    if not indices or not DB_FILE.is_file():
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


def format_context(matched_candidates: dict) -> str:
    if not matched_candidates:
        return ""
    return "".join(
        f"=== PROFILE FILE: {filename} (score={data['score']}) ===\n{data['excerpts']}\n\n"
        for filename, data in matched_candidates.items()
    )


def should_refresh_retrieval(user_query: str, active_context: str) -> bool:
    """Refreshes vector retrieval when no context exists or a new search/role is requested."""
    if not active_context:
        return True
    lowered = user_query.lower().strip()
    follow_up_markers = (
        "which one",
        "which of",
        "compare",
        "tell me more",
        "more about",
        "his ",
        "her ",
        "their ",
        "those ",
        "that candidate",
        "summarize",
        "why did you",
    )
    if any(lowered.startswith(marker) or marker in lowered for marker in follow_up_markers):
        return False
    return True


def append_chat_log(session_id: str, user_text: str, assistant_text: str):
    history = load_json_file(CHAT_HISTORY_FILE, [])
    history.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": session_id,
            "user": user_text,
            "assistant": assistant_text,
        }
    )
    save_json_file(CHAT_HISTORY_FILE, history, indent=2)


def run_chat_turn(
    messages: list,
    pointers,
    mmap_matrix,
    user_input: str,
    active_context: str,
    session_id: str,
    force_new_search: bool = False,
    max_history_messages: int = 10,
):
    """Executes one conversational RAG turn while retaining memory."""
    search_query = user_input
    if force_new_search or should_refresh_retrieval(user_input, active_context):
        matched = retrieve_top_candidates(pointers, mmap_matrix, search_query)
        new_ctx = format_context(matched)
        if new_ctx:
            active_context = new_ctx

    context_section = active_context if active_context else "No candidate excerpts retrieved yet."
    turn_payload = f"Candidate Profiles:\n{context_section}\n\nUser Message: {user_input}"

    messages.append({"role": "user", "content": turn_payload})

    # Keep system message + most recent N-1 messages to bound context size
    if len(messages) > max_history_messages:
        bounded_messages = [messages[0]] + messages[-(max_history_messages - 1) :]
    else:
        bounded_messages = messages

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=bounded_messages,
    )
    reply = response["message"]["content"]
    messages.append({"role": "assistant", "content": reply})
    append_chat_log(session_id, user_input, reply)
    return reply, active_context


def export_shortlist_from_memory(messages: list, active_context: str, skill_requirement: str):
    """Exports structured JSON shortlist grounded in current memory and active excerpts."""
    recent_chat = "\n".join(
        f"{m['role'].upper()}: {m['content'][:1500]}" for m in messages[1:]
    )
    prompt = (
        "You are a technical recruiter screening candidate resumes.\n"
        "Using the Candidate Profiles and Conversation History below, output ONLY a valid JSON array "
        "of objects with keys: \"filename\", \"role_fit\", \"matching_skills\", \"experience_summary\".\n"
        "Rules:\n"
        "1. Only include candidates genuinely matching the required role/skills.\n"
        "2. Do NOT invent skills or details not present in the excerpts.\n"
        "3. Return [] if no candidates match.\n\n"
        f"Required Skill Set / Focus: {skill_requirement}\n\n"
        f"Candidate Profiles:\n{active_context}\n\n"
        f"Conversation History:\n{recent_chat}"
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

    results = load_json_file(RESULTS_FILE, [])
    results.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "required_skills": skill_requirement,
            "shortlisted_candidates": shortlisted,
        }
    )
    save_json_file(RESULTS_FILE, results, indent=2)
    return shortlisted


if __name__ == "__main__":
    while True:
        folder_input = input("Enter folder path containing resume PDFs: ").strip().strip('"').strip("'")
        folder = Path(folder_input)
        if folder.is_dir():
            break
        print("Invalid folder path. Please try again.\n")

    if not sync_and_index_folder(folder):
        print("No valid PDF resumes found.")
        raise SystemExit(1)

    index_pointers, mapped_embeddings = load_search_index()

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    chat_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    current_context = ""
    last_topic = ""

    print("Commands: '/new <skills>' to force fresh retrieval | '/export' to save JSON shortlist | 'exit'\n")

    while True:
        raw_input_text = input("You: ").strip()
        if not raw_input_text:
            continue
        if raw_input_text.lower() in ("exit", "quit"):
            break

        if raw_input_text.lower() == "/export":
            target_skills = last_topic or "Current discussed role and skills"
            shortlist = export_shortlist_from_memory(chat_messages, current_context, target_skills)
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(shortlist, indent=2)}\n")
            continue

        force_new = False
        query_text = raw_input_text
        if raw_input_text.lower().startswith("/new "):
            force_new = True
            query_text = raw_input_text[5:].strip()
            if not query_text:
                print("Please provide skills after /new.\n")
                continue

        if force_new or not current_context:
            last_topic = query_text

        reply, current_context = run_chat_turn(
            messages=chat_messages,
            pointers=index_pointers,
            mmap_matrix=mapped_embeddings,
            user_input=query_text,
            active_context=current_context,
            session_id=session_id,
            force_new_search=force_new,
        )
        print(f"\nAssistant:\n{reply}\n")