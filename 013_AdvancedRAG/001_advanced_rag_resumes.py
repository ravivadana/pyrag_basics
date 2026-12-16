import json
import re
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

CHILD_CHUNK_SIZE = 250
CHILD_OVERLAP = 40
PARENT_CHUNK_SIZE = 1000
PARENT_OVERLAP = 120

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "shortlisted_results.json"

SYSTEM_PROMPT = (
    "You are an Advanced RAG technical recruiter assistant screening candidate resumes. "
    "Ground every claim strictly in the provided Compressed Resume Evidence and conversation history. "
    "Do NOT invent skills, companies, dates, or facts not present in the evidence."
)


def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(conn):
    """Creates parent_chunks, chunks (child chunks), and chat_memory tables."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS parent_chunks (
            parent_id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            parent_idx INTEGER NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_parent_file ON parent_chunks(filename)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            row_idx INTEGER PRIMARY KEY,
            filename TEXT NOT NULL,
            parent_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            FOREIGN KEY(parent_id) REFERENCES parent_chunks(parent_id)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_filename ON chunks(filename)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_id)")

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


def extract_pdf_text(filepath: Path) -> str:
    reader = PdfReader(str(filepath))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def build_parent_child_units(filename: str, full_text: str):
    """Splits text into ~1000-char parent sections and ~250-char child chunks linked to parents."""
    units = []
    p_start = 0
    p_idx = 0
    p_step = max(1, PARENT_CHUNK_SIZE - PARENT_OVERLAP)

    while p_start < len(full_text):
        p_text = full_text[p_start : p_start + PARENT_CHUNK_SIZE].strip()
        if p_text:
            c_start = 0
            c_step = max(1, CHILD_CHUNK_SIZE - CHILD_OVERLAP)
            child_texts = []
            while c_start < len(p_text):
                c_text = p_text[c_start : c_start + CHILD_CHUNK_SIZE].strip()
                if c_text:
                    child_texts.append(c_text)
                c_start += c_step
            if not child_texts:
                child_texts = [p_text]
            units.append((filename, p_idx, p_text, child_texts))
            p_idx += 1
        p_start += p_step
    return units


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
        print(f"  Embedded batch {idx}: {done}/{total} child chunks")

    elapsed = time.perf_counter() - start_time
    print(f"Finished embedding {total} child chunks in {elapsed:.2f}s.")
    return np.vstack(all_vecs).astype(np.float32, copy=False)


def sync_and_index_folder(folder_path: Path):
    """Incrementally syncs PDFs, parent/child chunks, batched embeddings, and SQLite index."""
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
                print("All resumes and hybrid index entries are already up to date.\n")
                return True
            print("No chunks indexed yet.\n")
            return False

        matrix = load_existing_matrix()

        if removed_pdfs:
            print(f"Removing {len(removed_pdfs)} deleted profile(s) from hybrid index...")
            placeholders = ",".join("?" for _ in removed_pdfs)
            deleted_indices = {
                row[0]
                for row in conn.execute(
                    f"SELECT row_idx FROM chunks WHERE filename IN ({placeholders})",
                    tuple(removed_pdfs),
                ).fetchall()
            }
            conn.execute(f"DELETE FROM chunks WHERE filename IN ({placeholders})", tuple(removed_pdfs))
            conn.execute(f"DELETE FROM parent_chunks WHERE filename IN ({placeholders})", tuple(removed_pdfs))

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

        pending_child_items = []  # (filename, parent_id, child_text)
        next_row_idx = conn.execute("SELECT COALESCE(MAX(row_idx) + 1, 0) FROM chunks").fetchone()[0]

        if new_pdfs:
            print(f"Found {len(new_pdfs)} new resume(s) to index: {', '.join(new_pdfs)}")
            for filename in new_pdfs:
                full_text = extract_pdf_text(folder_path / filename)
                units = build_parent_child_units(filename, full_text)
                for fname, p_idx, p_text, child_texts in units:
                    cur = conn.execute(
                        "INSERT INTO parent_chunks (filename, parent_idx, text) VALUES (?, ?, ?)",
                        (fname, p_idx, p_text),
                    )
                    parent_id = int(cur.lastrowid)
                    for c_text in child_texts:
                        pending_child_items.append((fname, parent_id, c_text))
            conn.commit()

        if pending_child_items:
            print(f"Embedding {len(pending_child_items)} child chunk(s) in batches of {EMBED_BATCH_SIZE}...")
            new_block = embed_texts_in_batches(
                [c_text for _, _, c_text in pending_child_items],
                batch_size=EMBED_BATCH_SIZE,
            )

            new_rows = []
            for offset, (fname, parent_id, c_text) in enumerate(pending_child_items):
                new_rows.append((next_row_idx + offset, fname, parent_id, c_text))

            conn.executemany(
                "INSERT INTO chunks (row_idx, filename, parent_id, text) VALUES (?, ?, ?, ?)",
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
        parent_count = conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()[0]
        print(f"Sync complete! Child Chunks: {final_count} | Parent Sections: {parent_count}\n")
        return final_count > 0


def load_search_index():
    if not DB_FILE.is_file() or not EMBEDDINGS_NPY.is_file():
        return [], np.empty((0, 0), dtype=np.float32)

    with sqlite3.connect(DB_FILE) as conn:
        pointers = conn.execute(
            "SELECT row_idx, filename, parent_id FROM chunks ORDER BY row_idx ASC"
        ).fetchall()

    if not pointers:
        return [], np.empty((0, 0), dtype=np.float32)

    mmap_matrix = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    if mmap_matrix.shape[0] != len(pointers):
        raise ValueError("Mismatch between SQLite child chunks count and embeddings.npy row count.")

    print(f"Memory-mapped {len(pointers)} child vectors (shape: {mmap_matrix.shape}).\n")
    return pointers, mmap_matrix


def rewrite_and_expand_query(query: str) -> list[str]:
    """Query rewrite & expansion: produces concise search queries for better recall."""
    prompt = (
        "Rewrite and expand this resume screening query into up to 3 concise search queries "
        "covering skills, roles, tools, and domain keywords.\n"
        "Return ONLY JSON: {\"queries\": [\"...\", \"...\"]}\n\n"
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
        expanded = [str(q).strip() for q in data.get("queries", []) if str(q).strip()]
    except json.JSONDecodeError:
        expanded = []
    all_queries = [query] + expanded
    return list(dict.fromkeys(all_queries))[:3]


def extract_terms(text: str) -> list[str]:
    tokens = [
        w.strip(".,!?;:()[]{}\"'").lower()
        for w in text.split()
        if len(w.strip(".,!?;:()[]{}\"'")) >= 2
    ]
    stopwords = {
        "the", "and", "for", "with", "who", "has", "have", "from", "into",
        "about", "role", "skills", "which", "compare", "tell", "more", "why",
    }
    return [t for t in tokens if t not in stopwords]


def hybrid_retrieve_and_rerank(pointers, mmap_matrix, query: str, top_parents: int = 4):
    """Runs multi-query vector + lexical RRF fusion, expands to parent chunks, and reranks."""
    if not pointers or mmap_matrix.size == 0:
        return "", []

    queries = rewrite_and_expand_query(query)
    rrf_scores = defaultdict(float)

    with sqlite3.connect(DB_FILE) as conn:
        all_rows = conn.execute(
            "SELECT c.row_idx, c.filename, c.parent_id, c.text, p.text AS parent_text "
            "FROM chunks c JOIN parent_chunks p ON c.parent_id = p.parent_id"
        ).fetchall()

    row_lookup = {int(r[0]): r for r in all_rows}
    query_terms = extract_terms(" ".join(queries))[:8]

    for q_str in queries:
        q_vec = embed_texts_in_batches([q_str], batch_size=1)[0]
        vec_scores = mmap_matrix @ q_vec
        k_vec = min(8, len(vec_scores))
        top_vec_idx = np.argpartition(vec_scores, -k_vec)[-k_vec:]
        top_vec_idx = top_vec_idx[np.argsort(vec_scores[top_vec_idx])[::-1]]

        for rank, idx in enumerate(top_vec_idx, start=1):
            rrf_scores[int(idx)] += 1.0 / (60.0 + rank)

    # Lexical term matching score for exact skills/tools
    if query_terms:
        lex_hits = []
        for r_idx, _, _, c_text, _ in all_rows:
            low = c_text.lower()
            matches = sum(1 for t in query_terms if t in low)
            if matches > 0:
                lex_hits.append((matches, int(r_idx)))
        lex_hits.sort(key=lambda x: x[0], reverse=True)
        for rank, (_, r_idx) in enumerate(lex_hits[:8], start=1):
            rrf_scores[r_idx] += 1.0 / (60.0 + rank)

    ranked_child_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

    # Collect unique parent chunks from top fused child hits
    parent_candidates = {}
    for c_idx in ranked_child_indices:
        if c_idx not in row_lookup:
            continue
        _, fname, p_id, _, p_text = row_lookup[c_idx]
        p_id = int(p_id)
        if p_id not in parent_candidates:
            parent_candidates[p_id] = {
                "parent_id": p_id,
                "filename": fname,
                "text": p_text,
                "rrf": rrf_scores[c_idx],
            }
        if len(parent_candidates) >= top_parents + 2:
            break

    candidate_list = list(parent_candidates.values())

    # Cross-style LLM reranking over candidate parent chunks
    if len(candidate_list) > 1:
        items_payload = [
            {"id": c["parent_id"], "filename": c["filename"], "excerpt": c["text"][:900]}
            for c in candidate_list
        ]
        rerank_prompt = (
            "Score each resume parent passage from 0 to 10 for relevance to the recruiter query.\n"
            "Return ONLY JSON: {\"scores\": [{\"id\": <int>, \"score\": <number>}]}\n\n"
            f"Query: {query}\n\n"
            f"Passages:\n{json.dumps(items_payload, ensure_ascii=False)}"
        )
        resp = ollama.chat(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": rerank_prompt}],
            format="json",
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        try:
            parsed = json.loads(resp["message"]["content"])
            score_map = {
                int(item["id"]): float(item["score"])
                for item in parsed.get("scores", [])
                if "id" in item and "score" in item
            }
            for c in candidate_list:
                c["rerank_score"] = score_map.get(c["parent_id"], c["rrf"])
            candidate_list.sort(key=lambda x: x["rerank_score"], reverse=True)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    selected_parents = candidate_list[:top_parents]
    compressed_passages = []

    for item in selected_parents:
        compressed = compress_context_for_query(query, item["filename"], item["text"])
        compressed_passages.append((item["filename"], compressed))

    grouped = defaultdict(list)
    for fname, comp_text in compressed_passages:
        grouped[fname].append(comp_text)

    final_context = "".join(
        f"=== FILE: {fname} ===\n" + "\n...\n".join(texts) + "\n\n"
        for fname, texts in grouped.items()
    ).strip()
    return final_context, selected_parents


def compress_context_for_query(query: str, filename: str, parent_text: str) -> str:
    """Extracts only query-relevant facts/lines from a parent passage to reduce prompt noise."""
    if len(parent_text) <= 450:
        return parent_text

    prompt = (
        "Extract ONLY the sentences or bullet points from this resume passage that help answer "
        "the recruiter query. Keep exact facts, skills, roles, and dates; do not invent anything.\n\n"
        f"Query: {query}\n"
        f"File: {filename}\n"
        f"Passage:\n{parent_text[:1800]}"
    )
    resp = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    extracted = resp["message"]["content"].strip()
    return extracted if extracted else parent_text[:900]


def export_shortlist_from_context(session_id: str, context_text: str, skill_requirement: str):
    """Exports structured JSON shortlist grounded in compressed evidence and chat memory."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns)

    prompt = (
        "You are a technical recruiter screening candidate resumes using Advanced RAG evidence.\n"
        "Return ONLY a valid JSON array of objects with keys: "
        '"filename", "role_fit", "matching_skills", "experience_summary".\n'
        "Rules:\n"
        "1. Only include candidates supported by the Compressed Resume Evidence.\n"
        "2. Do NOT invent skills, companies, or details not in the evidence.\n"
        "3. Return [] if no candidates match.\n\n"
        f"Required Skill Set / Role: {skill_requirement}\n\n"
        f"Compressed Resume Evidence:\n{context_text}\n\n"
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


def run_advanced_rag_turn(
    pointers,
    mmap_matrix,
    user_input: str,
    active_context: str,
    session_id: str,
    max_history_messages: int = 10,
):
    """Executes one Advanced RAG turn: rewrite -> hybrid RRF + parent expansion + rerank + compress -> LLM."""
    retrieved_ctx, selected_parents = hybrid_retrieve_and_rerank(
        pointers=pointers,
        mmap_matrix=mmap_matrix,
        query=user_input,
        top_parents=4,
    )
    if retrieved_ctx:
        active_context = retrieved_ctx

    context_to_use = active_context if active_context else "No resume evidence retrieved."
    turn_payload = f"Compressed Resume Evidence:\n{context_to_use}\n\nUser Question: {user_input}"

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
    return reply, active_context, len(selected_parents)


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
        reply, current_context, parent_count = run_advanced_rag_turn(
            pointers=index_pointers,
            mmap_matrix=mapped_embeddings,
            user_input=raw_input_text,
            active_context=current_context,
            session_id=session_id,
        )
        print(f"\nAssistant [reranked_parents={parent_count}]:\n{reply}\n")