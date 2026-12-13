# Graph RAG Resume Screening Pipeline (`001_extract_graph_from_chunks_rag.py`)

A local resume screening pipeline that combines **batched vector embeddings** (`nomic-embed-text`), **chunk-level knowledge graph extraction** (`llama3.2`), **SQLite persistence** (`chunks.db`), and **memory-mapped NumPy similarity search** (`embeddings.npy`) with **session-based chat memory** and **JSON shortlist export**.

---

## 1. How This Pipeline Works & Improves Over Earlier RAG Approaches

- **Incremental PDF Sync (`sync_and_index_folder`):** Detects newly added `.pdf` files and deleted `.pdf` files relative to `chunks.db`, re-indexing only new files and compacting `row_idx` alignment across `chunks`, `graph_nodes`, `graph_edges`, and `embeddings.npy`.
- **Batched Embeddings with Warm Models (`embed_texts_in_batches`):** Embeds chunks in batches of `EMBED_BATCH_SIZE = 24` with `keep_alive = "10m"` and applies row-wise L2 normalization in `float32`.
- **Chunk-Level Graph Extraction (`extract_graph_from_chunk` & `store_chunk_graph`):** Prompts `llama3.2` (`format="json"`) per chunk to extract entity `nodes` (`CANDIDATE`, `SKILL`, `ROLE`, `COMPANY`, `EDUCATION`, `DOMAIN`) and directed `edges` (`HAS_SKILL`, `HELD_ROLE`, `WORKED_AT`, `STUDIED_AT`, `EXPERIENCED_IN`) tied to `filename` and `chunk_row_idx`.
- **Hybrid Vector + Graph Neighborhood Retrieval (`retrieve_graph_rag_context` & `expand_graph_neighborhood`):** Ranks chunks via `mmap_matrix @ query_vec`, seeds top candidate filenames and chunk indices, expands matching graph nodes (`norm_name LIKE ?` and seed filenames) up to `max_edges = 35`, and assembles graph triples alongside supporting chunk excerpts.
- **Persistent Session Memory & Shortlist Export:** Stores user and assistant turns in SQLite `chat_memory` keyed by `session_id` (allowing session resume across runs) and exports structured JSON shortlists via `/export` to `shortlisted_results.json`.

---

## 2. Prerequisites & Dependencies

- **Python 3.9+** (`sqlite3` is in the standard library)
- **Ollama** running locally with both models pulled:
  ```bash
  ollama pull nomic-embed-text
  ollama pull llama3.2
  ```
- **Python packages:**
  ```bash
  pip install numpy ollama pypdf
  ```

---

## 3. Storage & Output Artifacts (`outputs/<script_stem>/`)

When run as `001_extract_graph_from_chunks_rag.py`, outputs are written under `outputs/001_extract_graph_from_chunks_rag/`:

- **`chunks.db` (SQLite):**
  - `chunks`: `row_idx` (PK), `filename`, `text`
  - `chat_memory`: `id` (PK autoincrement), `session_id`, `role` (`user` | `assistant`), `content`, `timestamp`
  - `graph_nodes`: `id` (PK autoincrement), `name`, `norm_name`, `node_type`, `filename`, `chunk_row_idx`
  - `graph_edges`: `id` (PK autoincrement), `source_node_id`, `relation`, `target_node_id`, `filename`, `chunk_row_idx`
- **`embeddings.npy`:** 2D L2-normalized `float32` matrix memory-mapped at query time (`mmap_mode="r"`).
- **`shortlisted_results.json`:** Appended JSON entries containing `timestamp`, `session_id`, `required_skills`, and `shortlisted_candidates`.

---

## 4. Running & Interactive Commands

```bash
python 001_extract_graph_from_chunks_rag.py
```

1. Enter the directory path containing resume `.pdf` files.
2. Syncs new/removed PDFs, builds or updates `embeddings.npy`, and extracts graph nodes/edges for new chunks.
3. Optionally resume a recent `session_id` from SQLite or press **Enter** to start a new timestamped session.
4. During chat:
   - Ask screening, comparison, or skill/employer relationship questions.
   - Type `/export` to generate and append a structured shortlist to `shortlisted_results.json`.
   - Type `exit` or `quit` to end the session.

---

## 5. Complete Source Code (`001_extract_graph_from_chunks_rag.py`)

```python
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

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "shortlisted_results.json"

SYSTEM_PROMPT = (
    "You are a Graph RAG technical recruiter assistant screening candidate resumes. "
    "Ground every claim strictly in the provided Knowledge Graph relationships, Candidate Excerpts, "
    "and conversation history. Do NOT invent skills, companies, dates, or facts not present in the evidence."
)


def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(conn):
    """Creates chunks, chat_memory, graph_nodes, and graph_edges tables."""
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

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS graph_nodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            norm_name TEXT NOT NULL,
            node_type TEXT NOT NULL,
            filename TEXT NOT NULL,
            chunk_row_idx INTEGER NOT NULL,
            UNIQUE(norm_name, node_type, filename, chunk_row_idx)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_graph_nodes_norm ON graph_nodes(norm_name, node_type)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_graph_nodes_file ON graph_nodes(filename)")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS graph_edges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_node_id INTEGER NOT NULL,
            relation TEXT NOT NULL,
            target_node_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            chunk_row_idx INTEGER NOT NULL,
            FOREIGN KEY(source_node_id) REFERENCES graph_nodes(id),
            FOREIGN KEY(target_node_id) REFERENCES graph_nodes(id)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_graph_edges_src ON graph_edges(source_node_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_graph_edges_dst ON graph_edges(target_node_id)")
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


def extract_graph_from_chunk(filename: str, chunk_text: str) -> dict:
    """Uses local LLM to extract entities and relationships from a resume chunk."""
    prompt = (
        "Extract a compact knowledge graph from this resume excerpt.\n"
        "Return ONLY a JSON object with two arrays:\n"
        '"nodes": [{"name": "...", "type": "CANDIDATE|SKILL|ROLE|COMPANY|EDUCATION|DOMAIN"}],\n'
        '"edges": [{"source": "...", "source_type": "...", "relation": "HAS_SKILL|HELD_ROLE|WORKED_AT|STUDIED_AT|EXPERIENCED_IN", "target": "...", "target_type": "..."}]\n'
        "Rules:\n"
        "- Use the candidate's name or filename as source when linking personal skills, roles, or employers.\n"
        "- Keep entity names concise and accurate to the text. Do not invent facts.\n\n"
        f"Filename: {filename}\n"
        f"Excerpt:\n{chunk_text[:2500]}"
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
        nodes = parsed.get("nodes", []) if isinstance(parsed, dict) else []
        edges = parsed.get("edges", []) if isinstance(parsed, dict) else []
        return {
            "nodes": [n for n in nodes if isinstance(n, dict) and n.get("name")],
            "edges": [e for e in edges if isinstance(e, dict) and e.get("source") and e.get("target")],
        }
    except json.JSONDecodeError:
        return {"nodes": [], "edges": []}


def upsert_node(conn, name: str, node_type: str, filename: str, chunk_row_idx: int) -> int:
    clean_name = " ".join(str(name).strip().split())
    clean_type = str(node_type or "ENTITY").strip().upper()
    norm_name = clean_name.lower()

    conn.execute(
        """
        INSERT OR IGNORE INTO graph_nodes (name, norm_name, node_type, filename, chunk_row_idx)
        VALUES (?, ?, ?, ?, ?)
        """,
        (clean_name, norm_name, clean_type, filename, chunk_row_idx),
    )
    row = conn.execute(
        """
        SELECT id FROM graph_nodes
        WHERE norm_name = ? AND node_type = ? AND filename = ? AND chunk_row_idx = ?
        """,
        (norm_name, clean_type, filename, chunk_row_idx),
    ).fetchone()
    return int(row[0])


def store_chunk_graph(conn, filename: str, chunk_row_idx: int, chunk_text: str):
    graph_data = extract_graph_from_chunk(filename, chunk_text)
    node_lookup = {}

    for n in graph_data["nodes"]:
        nid = upsert_node(conn, n["name"], n.get("type", "ENTITY"), filename, chunk_row_idx)
        node_lookup[(n["name"].strip().lower(), str(n.get("type", "ENTITY")).strip().upper())] = nid

    for e in graph_data["edges"]:
        src_name = str(e["source"]).strip()
        dst_name = str(e["target"]).strip()
        src_type = str(e.get("source_type", "ENTITY")).strip().upper()
        dst_type = str(e.get("target_type", "ENTITY")).strip().upper()
        relation = " ".join(str(e.get("relation", "RELATED_TO")).strip().upper().split())

        src_id = node_lookup.get((src_name.lower(), src_type))
        if src_id is None:
            src_id = upsert_node(conn, src_name, src_type, filename, chunk_row_idx)
            node_lookup[(src_name.lower(), src_type)] = src_id

        dst_id = node_lookup.get((dst_name.lower(), dst_type))
        if dst_id is None:
            dst_id = upsert_node(conn, dst_name, dst_type, filename, chunk_row_idx)
            node_lookup[(dst_name.lower(), dst_type)] = dst_id

        conn.execute(
            """
            INSERT INTO graph_edges (source_node_id, relation, target_node_id, filename, chunk_row_idx)
            VALUES (?, ?, ?, ?, ?)
            """,
            (src_id, relation, dst_id, filename, chunk_row_idx),
        )


def sync_and_index_folder(folder_path: Path, chunk_size=1000, overlap=150):
    """Incrementally syncs PDFs, batched embeddings, SQLite chunks, and SQLite knowledge graph."""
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
                print("All resumes and graph nodes are already up to date.\n")
                return True
            print("No chunks indexed yet.\n")
            return False

        matrix = load_existing_matrix()

        if removed_pdfs:
            print(f"Removing {len(removed_pdfs)} deleted profile(s) from chunks & graph...")
            placeholders = ",".join("?" for _ in removed_pdfs)
            deleted_indices = {
                row[0]
                for row in conn.execute(
                    f"SELECT row_idx FROM chunks WHERE filename IN ({placeholders})",
                    tuple(removed_pdfs),
                ).fetchall()
            }
            conn.execute(f"DELETE FROM graph_edges WHERE filename IN ({placeholders})", tuple(removed_pdfs))
            conn.execute(f"DELETE FROM graph_nodes WHERE filename IN ({placeholders})", tuple(removed_pdfs))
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
                conn.execute(
                    "UPDATE graph_nodes SET chunk_row_idx = ? WHERE chunk_row_idx = ?",
                    (new_idx, old_idx),
                )
                conn.execute(
                    "UPDATE graph_edges SET chunk_row_idx = ? WHERE chunk_row_idx = ?",
                    (new_idx, old_idx),
                )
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

            print("Extracting knowledge graph entities & relationships...")
            for i, (row_idx, filename, text) in enumerate(new_rows, start=1):
                print(f"  Graph extraction {i}/{len(new_rows)}: {filename} (chunk {row_idx})")
                store_chunk_graph(conn, filename, row_idx, text)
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
        node_count = conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0]
        edge_count = conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
        print(f"Sync complete! Chunks: {final_count} | Graph Nodes: {node_count} | Edges: {edge_count}\n")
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


def extract_query_terms(query: str) -> list[str]:
    tokens = [
        w.strip(".,!?;:()[]{}\"'").lower()
        for w in query.split()
        if len(w.strip(".,!?;:()[]{}\"'")) >= 2
    ]
    stopwords = {"the", "and", "for", "with", "who", "has", "have", "from", "into", "about", "role", "skills"}
    return [t for t in tokens if t not in stopwords]


def expand_graph_neighborhood(query: str, seed_filenames: list[str], seed_row_indices: list[int], max_edges: int = 35):
    """Finds matching graph nodes and traverses 1-2 hop relationships for relevant candidates."""
    if not DB_FILE.is_file():
        return [], []

    terms = extract_query_terms(query)
    triples = []
    extra_row_indices = set(seed_row_indices)

    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)
        matched_node_ids = set()

        for term in terms:
            rows = conn.execute(
                "SELECT id FROM graph_nodes WHERE norm_name LIKE ?",
                (f"%{term}%",),
            ).fetchall()
            matched_node_ids.update(int(r[0]) for r in rows)

        if seed_filenames:
            placeholders = ",".join("?" for _ in seed_filenames)
            rows = conn.execute(
                f"SELECT id FROM graph_nodes WHERE filename IN ({placeholders})",
                tuple(seed_filenames),
            ).fetchall()
            matched_node_ids.update(int(r[0]) for r in rows)

        if not matched_node_ids:
            return [], sorted(extra_row_indices)

        id_list = sorted(matched_node_ids)[:40]
        placeholders = ",".join("?" for _ in id_list)

        edge_rows = conn.execute(
            f"""
            SELECT
                s.name, s.node_type,
                e.relation,
                t.name, t.node_type,
                e.filename, e.chunk_row_idx
            FROM graph_edges e
            JOIN graph_nodes s ON e.source_node_id = s.id
            JOIN graph_nodes t ON e.target_node_id = t.id
            WHERE e.source_node_id IN ({placeholders}) OR e.target_node_id IN ({placeholders})
            LIMIT ?
            """,
            tuple(id_list) + tuple(id_list) + (max_edges,),
        ).fetchall()

        for s_name, s_type, rel, t_name, t_type, fname, r_idx in edge_rows:
            triples.append(f"[{fname}] ({s_type}: {s_name}) -[{rel}]-> ({t_type}: {t_name})")
            extra_row_indices.add(int(r_idx))

    unique_triples = list(dict.fromkeys(triples))
    return unique_triples, sorted(extra_row_indices)


def retrieve_graph_rag_context(pointers, mmap_matrix, query: str, top_chunks=10, top_candidates=4):
    """Combines vector similarity search with SQLite knowledge-graph expansion."""
    if not pointers or mmap_matrix.size == 0:
        return "", []

    query_vec = embed_texts_in_batches([query], batch_size=1)[0]

    scores = mmap_matrix @ query_vec
    k = min(top_chunks, len(scores))
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    seed_files = []
    seen_files = set()
    for idx in top_indices:
        _, fname = pointers[int(idx)]
        if fname not in seen_files:
            seen_files.add(fname)
            seed_files.append(fname)
        if len(seed_files) >= top_candidates:
            break

    graph_triples, expanded_indices = expand_graph_neighborhood(
        query=query,
        seed_filenames=seed_files,
        seed_row_indices=[int(i) for i in top_indices[:6]],
    )

    chunks_map = fetch_chunk_texts_by_indices(expanded_indices[:top_chunks])
    candidate_excerpts = defaultdict(list)
    for r_idx in expanded_indices[:top_chunks]:
        if r_idx in chunks_map:
            fname, text = chunks_map[r_idx]
            if fname in seen_files or len(seen_files) < top_candidates:
                candidate_excerpts[fname].append(text)

    graph_block = (
        "Knowledge Graph Relationships:\n" + "\n".join(f"- {tr}" for tr in graph_triples)
        if graph_triples
        else "Knowledge Graph Relationships:\n- None extracted for this query."
    )
    excerpts_block = "Supporting Resume Excerpts:\n" + "".join(
        f"=== FILE: {fname} ===\n" + "\n...\n".join(texts) + "\n\n"
        for fname, texts in candidate_excerpts.items()
    )
    return f"{graph_block}\n\n{excerpts_block}".strip(), graph_triples


def export_shortlist_from_graph_context(session_id: str, context_text: str, skill_requirement: str):
    """Exports structured JSON shortlist grounded in graph evidence and chat memory."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(f"{m['role'].upper()}: {m['content'][:1200]}" for m in recent_turns)

    prompt = (
        "You are a technical recruiter screening candidate resumes using Graph RAG evidence.\n"
        "Return ONLY a valid JSON array of objects with keys: "
        '"filename", "role_fit", "matching_skills", "experience_summary".\n'
        "Rules:\n"
        "1. Only include candidates supported by the Graph RAG evidence.\n"
        "2. Do NOT invent skills, companies, or details not in the evidence.\n"
        "3. Return [] if no candidates match.\n\n"
        f"Required Skill Set / Role: {skill_requirement}\n\n"
        f"Graph & Resume Evidence:\n{context_text}\n\n"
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


def run_graph_rag_turn(
    pointers,
    mmap_matrix,
    user_input: str,
    active_context: str,
    session_id: str,
    max_history_messages: int = 10,
):
    """Executes one multi-turn Graph RAG chat turn backed by SQLite chat memory."""
    retrieved_ctx, triples = retrieve_graph_rag_context(pointers, mmap_matrix, user_input)
    if retrieved_ctx:
        active_context = retrieved_ctx

    context_to_use = active_context if active_context else "No graph or resume evidence retrieved yet."
    turn_payload = f"{context_to_use}\n\nUser Question: {user_input}"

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
    return reply, active_context, len(triples)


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
            shortlist = export_shortlist_from_graph_context(session_id, current_context, target_skills)
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(shortlist, indent=2)}\n")
            continue

        last_topic = raw_input_text
        reply, current_context, triple_count = run_graph_rag_turn(
            pointers=index_pointers,
            mmap_matrix=mapped_embeddings,
            user_input=raw_input_text,
            active_context=current_context,
            session_id=session_id,
        )
        print(f"\nAssistant ({triple_count} graph edges used):\n{reply}\n")
```