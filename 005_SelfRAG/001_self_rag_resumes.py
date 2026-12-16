import json
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
EMBED_BATCH_SIZE = 24
OLLAMA_KEEP_ALIVE = "10m"
MAX_SELF_RAG_RETRIES = 1

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "shortlisted_results.json"

SYSTEM_PROMPT = (
    "You are a Self-RAG technical recruiter assistant screening candidate resumes. "
    "Ground every claim strictly in the provided Relevant Resume Excerpts and conversation history. "
    "Do NOT invent skills, companies, dates, or facts not present in the excerpts."
)


def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(conn):
    """Creates chunks and chat_memory tables."""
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

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_memory_session ON chat_memory(session_id, id)")
    conn.commit()


def save_chat_message(session_id: str, role: str, content: str):
    ensure_data_dir()
    ts = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)
        conn.execute(
            "INSERT INTO chat_memory (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, ts),
        )
        conn.commit()


def load_recent_chat_memory(session_id: str, max_messages: int = 10) -> list[dict]:
    if not DB_FILE.is_file():
        return []
    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)
        rows = conn.execute(
            """
            SELECT role, content FROM (
                SELECT id, role, content
                FROM chat_memory
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            ) sub
            ORDER BY id ASC
            """,
            (session_id, max_messages),
        ).fetchall()
    return [{"role": role, "content": content} for role, content in rows]


def list_recent_sessions(limit: int = 10) -> list[tuple[str, str, int]]:
    if not DB_FILE.is_file():
        return []
    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)
        return conn.execute(
            """
            SELECT session_id, MAX(timestamp) AS last_ts, COUNT(*) AS msg_count
            FROM chat_memory
            GROUP BY session_id
            ORDER BY last_ts DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()


def load_json_file(filepath: Path, default):
    if filepath.is_file():
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json_file(filepath: Path, data, indent=2):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def normalize_rows_in_place(matrix):
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    matrix /= norms
    return matrix


def load_existing_matrix():
    if not EMBEDDINGS_NPY.is_file():
        return np.empty((0, 0), dtype=np.float32)
    mmap_arr = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    return np.array(mmap_arr, dtype=np.float32, copy=True)


def embed_texts_in_batches(texts: list[str], batch_size: int = EMBED_BATCH_SIZE) -> np.ndarray:
    """Embeds strings in batches via Ollama and returns L2-normalized float32 vectors."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    all_vecs = []
    total = len(texts)
    start_time = time.perf_counter()

    for idx, start in enumerate(range(0, total, batch_size), start=1):
        batch = texts[start : start + batch_size]
        res = ollama.embed(model=EMBED_MODEL, input=batch, keep_alive=OLLAMA_KEEP_ALIVE)
        batch_arr = np.asarray(res["embeddings"], dtype=np.float32)
        if batch_arr.ndim == 1:
            batch_arr = batch_arr.reshape(1, -1)
        norms = np.linalg.norm(batch_arr, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        batch_arr /= norms
        all_vecs.append(batch_arr)
        done = min(start + batch_size, total)
        print(f"  Embedded batch {idx}: {done}/{total} chunks")

    elapsed = time.perf_counter() - start_time
    print(f"Finished embedding {total} chunks in {elapsed:.2f}s.")
    return np.vstack(all_vecs).astype(np.float32, copy=False)


def sync_and_index_folder(folder_path: Path, chunk_size=1000, overlap=150):
    """Incrementally syncs PDFs, batched embeddings, and SQLite chunks."""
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
                print("All resumes are already up to date.\n")
                return True
            print("No chunks indexed yet.\n")
            return False

        matrix = load_existing_matrix()

        if removed_pdfs:
            print(f"Removing {len(removed_pdfs)} deleted profile(s) from chunks...")
            placeholders = ",".join("?" for _ in removed_pdfs)
            deleted_indices = {
                row[0]
                for row in conn.execute(
                    f"SELECT row_idx FROM chunks WHERE filename IN ({placeholders})",
                    tuple(removed_pdfs),
                ).fetchall()
            }
            conn.execute(f"DELETE FROM chunks WHERE filename IN ({placeholders})", tuple(removed_pdfs))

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
                conn.execute("UPDATE chunks SET row_idx = ? WHERE row_idx = ?", (new_idx, old_idx))
            conn.commit()

        new_rows = []
        pending_chunks = []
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
                        pending_chunks.append((filename, text))
                    start += chunk_size - overlap

        if pending_chunks:
            print(f"Embedding {len(pending_chunks)} chunk(s) in batches of {EMBED_BATCH_SIZE}...")
            new_block = embed_texts_in_batches([t for _, t in pending_chunks], batch_size=EMBED_BATCH_SIZE)

            for offset, (filename, text) in enumerate(pending_chunks):
                row_idx = next_row_idx + offset
                new_rows.append((row_idx, filename, text))

            conn.executemany(
                "INSERT INTO chunks (row_idx, filename, text) VALUES (?, ?, ?)",
                new_rows,
            )
            conn.commit()

            if matrix.size == 0:
                matrix = new_block
            else:
                if matrix.ndim == 1 or matrix.shape[1] != new_block.shape[1]:
                    matrix = np.empty((0, new_block.shape[1]), dtype=np.float32)
                matrix = np.vstack([matrix, new_block])

        normalize_rows_in_place(matrix)
        np.save(EMBEDDINGS_NPY, matrix)

        final_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        print(f"Sync complete! Total chunks: {final_count}\n")
        return final_count > 0


def load_search_index():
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
    if not indices or not DB_FILE.is_file():
        return {}
    unique_indices = [int(i) for i in set(indices)]
    placeholders = ",".join("?" for _ in unique_indices)
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            f"SELECT row_idx, filename, text FROM chunks WHERE row_idx IN ({placeholders})",
            tuple(unique_indices),
        ).fetchall()
    return {row_idx: (filename, text) for row_idx, filename, text in rows}


def decide_retrieval_and_query(query: str, has_active_context: bool) -> tuple[bool, str]:
    """Self-RAG reflection step 1: decide whether to retrieve and refine the search query."""
    prompt = (
        "You are a Self-RAG query router for a resume screening system.\n"
        "Decide if retrieving resume chunks is needed for the user query.\n"
        "Return ONLY JSON: {\"retrieve\": true/false, \"search_query\": \"...\"}\n"
        "Rules:\n"
        "- Set retrieve=true when searching for candidates, skills, experience, roles, or new evidence.\n"
        "- Set retrieve=false only if has_active_context is true and the query is purely a follow-up/reformatting "
        "on already-retrieved resumes.\n"
        "- Keep search_query concise with key skills, roles, or candidate terms.\n\n"
        f"has_active_context: {str(has_active_context).lower()}\n"
        f"User Query: {query}"
    )
    resp = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    try:
        data = json.loads(resp["message"]["content"])
        should_retrieve = bool(data.get("retrieve", True))
        refined_query = str(data.get("search_query") or query).strip() or query
        return should_retrieve, refined_query
    except json.JSONDecodeError:
        return True, query


def vector_search_candidates(pointers, mmap_matrix, search_query: str, top_k: int = 8):
    if not pointers or mmap_matrix.size == 0:
        return []
    query_vec = embed_texts_in_batches([search_query], batch_size=1)[0]
    scores = mmap_matrix @ query_vec
    k = min(top_k, len(scores))
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    chunks_map = fetch_chunk_texts_by_indices([int(i) for i in top_indices])
    results = []
    for idx in top_indices:
        r_idx = int(idx)
        if r_idx in chunks_map:
            fname, text = chunks_map[r_idx]
            results.append((r_idx, fname, float(scores[r_idx]), text))
    return results


def grade_chunks_relevance(query: str, candidate_chunks: list[tuple[int, str, float, str]]):
    """Self-RAG reflection step 2 (ISREL): keeps only chunks relevant to the query."""
    relevant = []
    for r_idx, fname, score, text in candidate_chunks:
        prompt = (
            "Grade whether this resume excerpt is RELEVANT to answering the recruiter query.\n"
            "Return ONLY JSON: {\"relevant\": true/false, \"reason\": \"short reason\"}\n\n"
            f"Query: {query}\n"
            f"Resume File: {fname}\n"
            f"Excerpt:\n{text[:1500]}"
        )
        resp = ollama.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        try:
            verdict = json.loads(resp["message"]["content"])
            is_rel = bool(verdict.get("relevant", False))
        except json.JSONDecodeError:
            is_rel = True
        if is_rel:
            relevant.append((r_idx, fname, score, text))

    # Fallback to top retrieved chunk if grader filtered everything out
    if not relevant and candidate_chunks:
        relevant.append(candidate_chunks[0])
    return relevant


def format_excerpts_context(relevant_chunks: list[tuple[int, str, float, str]]) -> str:
    grouped = defaultdict(list)
    for _, fname, _, text in relevant_chunks:
        grouped[fname].append(text[:1200])
    return "".join(
        f"=== FILE: {fname} ===\n" + "\n...\n".join(texts) + "\n\n"
        for fname, texts in grouped.items()
    ).strip()


def critique_answer(query: str, evidence_context: str, answer: str) -> dict:
    """Self-RAG reflection step 3 (ISSUP & ISUSE): checks grounding and usefulness."""
    prompt = (
        "Evaluate the assistant's answer against the Resume Evidence and User Query.\n"
        "Return ONLY JSON with:\n"
        '"support": "SUPPORTED" | "PARTIAL" | "UNSUPPORTED",\n'
        '"utility": "USEFUL" | "NOT_USEFUL",\n'
        '"feedback": "brief instruction to improve if needed"\n\n'
        f"User Query: {query}\n\n"
        f"Resume Evidence:\n{evidence_context[:3500]}\n\n"
        f"Draft Answer:\n{answer[:2000]}"
    )
    resp = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    try:
        parsed = json.loads(resp["message"]["content"])
        return {
            "support": str(parsed.get("support", "SUPPORTED")).upper(),
            "utility": str(parsed.get("utility", "USEFUL")).upper(),
            "feedback": str(parsed.get("feedback", "")).strip(),
        }
    except json.JSONDecodeError:
        return {"support": "SUPPORTED", "utility": "USEFUL", "feedback": ""}


def export_shortlist_from_context(session_id: str, context_text: str, skill_requirement: str):
    """Exports structured JSON shortlist grounded in verified excerpts and chat memory."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns)

    prompt = (
        "You are a technical recruiter screening candidate resumes using Self-RAG evidence.\n"
        "Return ONLY a valid JSON array of objects with keys: "
        '"filename", "role_fit", "matching_skills", "experience_summary".\n'
        "Rules:\n"
        "1. Only include candidates supported by the provided Resume Evidence.\n"
        "2. Do NOT invent skills, companies, or details not in the evidence.\n"
        "3. Return [] if no candidates match.\n\n"
        f"Required Skill Set / Role: {skill_requirement}\n\n"
        f"Resume Evidence:\n{context_text}\n\n"
        f"Recent Conversation:\n{chat_summary}"
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    raw = response["message"]["content"]
    try:
        parsed = json.loads(raw)
        shortlisted = parsed if isinstance(parsed, list) else next(iter(parsed.values()), [])
    except json.JSONDecodeError:
        shortlisted = []

    results = load_json_file(RESULTS_FILE, [])
    results.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": session_id,
            "required_skills": skill_requirement,
            "shortlisted_candidates": shortlisted,
        }
    )
    save_json_file(RESULTS_FILE, results, indent=2)
    return shortlisted


def run_self_rag_turn(
    pointers,
    mmap_matrix,
    user_input: str,
    active_context: str,
    session_id: str,
    max_history_messages: int = 10,
):
    """Executes a Self-RAG turn with retrieval routing, relevance grading, and answer critique."""
    should_retrieve, search_query = decide_retrieval_and_query(
        query=user_input,
        has_active_context=bool(active_context),
    )

    kept_count = 0
    if should_retrieve:
        raw_hits = vector_search_candidates(pointers, mmap_matrix, search_query=search_query, top_k=8)
        relevant_hits = grade_chunks_relevance(query=user_input, candidate_chunks=raw_hits)
        kept_count = len(relevant_hits)
        if relevant_hits:
            active_context = format_excerpts_context(relevant_hits)

    context_to_use = active_context if active_context else "No relevant resume evidence found."
    turn_payload = f"Relevant Resume Excerpts:\n{context_to_use}\n\nUser Question: {user_input}"

    save_chat_message(session_id, "user", turn_payload)
    db_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + db_turns

    reply = ""
    critique = {"support": "SUPPORTED", "utility": "USEFUL", "feedback": ""}

    for attempt in range(MAX_SELF_RAG_RETRIES + 1):
        attempt_messages = list(messages)
        if attempt > 0 and critique["feedback"]:
            attempt_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Revise your previous response to fix this critique: {critique['feedback']}. "
                        "Strictly use only facts present in the Relevant Resume Excerpts."
                    ),
                }
            )
        response = ollama.chat(
            model=CHAT_MODEL,
            messages=attempt_messages,
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        reply = response["message"]["content"]
        critique = critique_answer(user_input, context_to_use, reply)
        if critique["support"] == "SUPPORTED" and critique["utility"] == "USEFUL":
            break

    save_chat_message(session_id, "assistant", reply)
    meta = {
        "retrieved": should_retrieve,
        "relevant_chunks": kept_count,
        "support": critique["support"],
        "utility": critique["utility"],
    }
    return reply, active_context, meta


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

    recent_sessions = list_recent_sessions(limit=5)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if recent_sessions:
        print("Recent chat sessions in SQLite:")
        for idx, (sid, last_ts, count) in enumerate(recent_sessions, start=1):
            print(f"  {idx}. {sid} ({count} msgs, last: {last_ts})")
        choice = input("Enter session_id to resume, or press Enter for a new session: ").strip()
        if choice:
            session_id = choice

    current_context = ""
    last_topic = ""

    print(
        f"\nActive session: {session_id}\n"
        "Commands: '/export' to save JSON shortlist | 'exit'\n"
    )

    while True:
        raw_input_text = input("You: ").strip()
        if not raw_input_text:
            continue
        if raw_input_text.lower() in ("exit", "quit"):
            break

        if raw_input_text.lower() == "/export":
            target_skills = last_topic or "Current discussed role and skills"
            shortlist = export_shortlist_from_context(session_id, current_context, target_skills)
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(shortlist, indent=2)}\n")
            continue

        last_topic = raw_input_text
        reply, current_context, meta = run_self_rag_turn(
            pointers=index_pointers,
            mmap_matrix=mapped_embeddings,
            user_input=raw_input_text,
            active_context=current_context,
            session_id=session_id,
        )
        print(
            f"\nAssistant [retrieve={meta['retrieved']}, relevant_chunks={meta['relevant_chunks']}, "
            f"support={meta['support']}, utility={meta['utility']}]:\n{reply}\n"
        )