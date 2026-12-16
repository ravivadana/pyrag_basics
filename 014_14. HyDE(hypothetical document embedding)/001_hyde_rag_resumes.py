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
DEFAULT_TOP_K = 6

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "shortlisted_results.json"

SYSTEM_PROMPT = (
    "You are a HyDE RAG technical recruiter assistant screening candidate resumes. "
    "Ground every claim strictly in the provided Real Resume Excerpts and conversation history. "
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


def normalize_vec(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(v)
    if norm > 0:
        v /= norm
    return v


def load_existing_matrix():
    if not EMBEDDINGS_NPY.is_file():
        return np.empty((0, 0), dtype=np.float32)
    mmap_arr = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    return np.array(mmap_arr, dtype=np.float32, copy=True)


def extract_pdf_text(filepath: Path) -> str:
    reader = PdfReader(str(filepath))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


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
                full_text = extract_pdf_text(folder_path / filename)
                start = 0
                step = max(1, chunk_size - overlap)
                while start < len(full_text):
                    end = start + chunk_size
                    text = full_text[start:end].strip()
                    if text:
                        pending_chunks.append((filename, text))
                    start += step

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


def generate_hypothetical_resume(query: str) -> str:
    """HyDE step 1: generates a hypothetical resume passage matching the recruiter query."""
    prompt = (
        "Write a concise, realistic candidate resume excerpt (150-220 words) that would strongly "
        "match this recruiter search query. Include realistic skills, tools, job responsibilities, "
        "and experience phrasing.\n\n"
        f"Recruiter Query: {query}"
    )
    resp = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    hyp_doc = resp["message"]["content"].strip()
    return hyp_doc if hyp_doc else query


def retrieve_hyde_chunks(
    pointers,
    mmap_matrix,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    hyde_weight: float = 0.75,
):
    """HyDE step 2 & 3: embeds hypothetical resume (blended with query) and retrieves real chunks."""
    if not pointers or mmap_matrix.size == 0:
        return "", "", []

    hyp_doc = generate_hypothetical_resume(query)
    vecs = embed_texts_in_batches([hyp_doc, query], batch_size=2)
    hyp_vec = normalize_vec(vecs[0])
    query_vec = normalize_vec(vecs[1])

    blended_vec = normalize_vec(hyde_weight * hyp_vec + (1.0 - hyde_weight) * query_vec)
    scores = mmap_matrix @ blended_vec

    k = min(top_k, len(scores))
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    chunks_map = fetch_chunk_texts_by_indices([int(i) for i in top_indices])
    grouped = defaultdict(list)
    selected_hits = []

    for idx in top_indices:
        r_idx = int(idx)
        if r_idx in chunks_map:
            fname, text = chunks_map[r_idx]
            score = float(scores[r_idx])
            selected_hits.append((r_idx, fname, score))
            grouped[fname].append(f"[chunk #{r_idx} | hyde_score={score:.3f}]\n{text}")

    real_context = "".join(
        f"=== FILE: {fname} ===\n" + "\n...\n".join(excerpts) + "\n\n"
        for fname, excerpts in grouped.items()
    ).strip()
    return real_context, hyp_doc, selected_hits


def export_shortlist_from_context(session_id: str, context_text: str, skill_requirement: str):
    """Exports structured JSON shortlist grounded in real resume excerpts and chat memory."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns)

    prompt = (
        "You are a technical recruiter screening candidate resumes using HyDE RAG evidence.\n"
        "Return ONLY a valid JSON array of objects with keys: "
        '"filename", "role_fit", "matching_skills", "experience_summary".\n'
        "Rules:\n"
        "1. Only include candidates supported by the Real Resume Excerpts.\n"
        "2. Do NOT invent skills, companies, or details not in the excerpts.\n"
        "3. Return [] if no candidates match.\n\n"
        f"Required Skill Set / Role: {skill_requirement}\n\n"
        f"Real Resume Excerpts:\n{context_text}\n\n"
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


def run_hyde_rag_turn(
    pointers,
    mmap_matrix,
    user_input: str,
    active_context: str,
    session_id: str,
    top_k: int = DEFAULT_TOP_K,
    max_history_messages: int = 10,
):
    """Executes one HyDE RAG turn and grounds the LLM strictly in real retrieved chunks."""
    retrieved_ctx, hyp_doc, hits = retrieve_hyde_chunks(
        pointers=pointers,
        mmap_matrix=mmap_matrix,
        query=user_input,
        top_k=top_k,
    )
    if retrieved_ctx:
        active_context = retrieved_ctx

    context_to_use = active_context if active_context else "No matching resume excerpts found."
    turn_payload = f"Real Resume Excerpts:\n{context_to_use}\n\nUser Question: {user_input}"

    save_chat_message(session_id, "user", turn_payload)
    db_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + db_turns

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=messages,
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    reply = response["message"]["content"]
    save_chat_message(session_id, "assistant", reply)
    return reply, active_context, hyp_doc, len(hits)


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
        reply, current_context, hyp_doc, hit_count = run_hyde_rag_turn(
            pointers=index_pointers,
            mmap_matrix=mapped_embeddings,
            user_input=raw_input_text,
            active_context=current_context,
            session_id=session_id,
            top_k=DEFAULT_TOP_K,
        )
        print(f"\n[Hypothetical Resume Draft used for embedding search]:\n{hyp_doc}\n")
        print(f"Assistant [real_chunks_matched={hit_count}]:\n{reply}\n")