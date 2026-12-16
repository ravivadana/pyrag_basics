import asyncio
import json
import math
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.1"
EMBED_BATCH_SIZE = 24
OLLAMA_KEEP_ALIVE = "10m"
DEFAULT_BRANCH = "general"

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "branched_results.json"

SYSTEM_PROMPT = (
    "You are a Branched RAG assistant. "
    "Ground every claim strictly in the provided Multi-Branch Evidence Excerpts and conversation history. "
    "Cite sources like [branch/filename] and do NOT invent facts not present in the excerpts."
)


@dataclass
class RetrievalHit:
    row_idx: int
    branch: str
    filename: str
    score: float
    text: str


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(conn: sqlite3.Connection) -> None:
    """Creates branch-aware chunks and chat_memory tables."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            row_idx INTEGER PRIMARY KEY,
            branch TEXT NOT NULL,
            filename TEXT NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_branch ON chunks(branch)")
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
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_memory_session ON chat_memory(session_id, id)"
    )
    conn.commit()


def save_chat_message(session_id: str, role: str, content: str) -> None:
    ensure_data_dir()
    ts = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)
        conn.execute(
            "INSERT INTO chat_memory (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, ts),
        )
        conn.commit()


def load_recent_chat_memory(session_id: str, max_messages: int = 10) -> List[dict]:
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


def list_recent_sessions(limit: int = 10) -> List[Tuple[str, str, int]]:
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


def save_json_file(filepath: Path, data, indent: int = 2) -> None:
    ensure_data_dir()
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def normalize_rows_in_place(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    matrix /= norms
    return matrix


def load_existing_matrix() -> np.ndarray:
    if not EMBEDDINGS_NPY.is_file():
        return np.empty((0, 0), dtype=np.float32)
    mmap_arr = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    return np.array(mmap_arr, dtype=np.float32, copy=True)


def embed_texts_in_batches(
    texts: List[str], batch_size: int = EMBED_BATCH_SIZE
) -> np.ndarray:
    """Embeds strings in batches via Ollama and returns L2-normalized float32 vectors."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    all_vecs = []
    total = len(texts)
    start_time = time.perf_counter()

    for idx, start in enumerate(range(0, total, batch_size), start=1):
        batch = texts[start : start + batch_size]
        res = ollama.embed(
            model=EMBED_MODEL, input=batch, keep_alive=OLLAMA_KEEP_ALIVE
        )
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


def discover_branch_pdfs(folder_path: Path) -> Dict[str, Tuple[str, Path]]:
    """
    Discovers PDFs in `folder_path` and its immediate subdirectories.
    Returns mapping: rel_key ("branch/file.pdf" or "file.pdf") -> (branch_name, filepath).
    """
    discovered: Dict[str, Tuple[str, Path]] = {}

    for f in sorted(folder_path.iterdir()):
        if f.is_file() and f.suffix.lower() == ".pdf":
            discovered[f.name] = (DEFAULT_BRANCH, f)
        elif f.is_dir():
            branch_name = f.name.strip()
            for sub_f in sorted(f.rglob("*.pdf")):
                if sub_f.is_file():
                    rel_key = f"{branch_name}/{sub_f.name}"
                    discovered[rel_key] = (branch_name, sub_f)

    return discovered


def sync_and_index_folder(
    folder_path: Path, chunk_size: int = 1000, overlap: int = 150
) -> bool:
    """Incrementally syncs branched PDFs into SQLite chunks.db and embeddings.npy."""
    ensure_data_dir()
    current_docs = discover_branch_pdfs(folder_path)
    current_keys = set(current_docs.keys())

    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)

        indexed_keys = {
            row[0]
            for row in conn.execute("SELECT DISTINCT filename FROM chunks").fetchall()
        }
        removed_keys = indexed_keys - current_keys
        new_keys = sorted(current_keys - indexed_keys)

        total_rows = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if not new_keys and not removed_keys:
            if total_rows > 0 and EMBEDDINGS_NPY.is_file():
                print(f"All branched documents are already up to date in {DATA_DIR}.\n")
                return True
            print("No chunks indexed yet.\n")
            return False

        matrix = load_existing_matrix()

        if removed_keys:
            print(f"Removing {len(removed_keys)} deleted document(s) from chunks...")
            placeholders = ",".join("?" for _ in removed_keys)
            conn.execute(
                f"DELETE FROM chunks WHERE filename IN ({placeholders})",
                tuple(removed_keys),
            )

            all_remaining = [
                row[0]
                for row in conn.execute(
                    "SELECT row_idx FROM chunks ORDER BY row_idx ASC"
                ).fetchall()
            ]
            if matrix.size > 0:
                matrix = (
                    matrix[all_remaining]
                    if all_remaining
                    else np.empty((0, matrix.shape[1]), dtype=np.float32)
                )

            for new_idx, old_idx in enumerate(all_remaining):
                conn.execute(
                    "UPDATE chunks SET row_idx = ? WHERE row_idx = ?", (new_idx, old_idx)
                )
            conn.commit()

        new_rows = []
        pending_chunks: List[Tuple[str, str, str]] = []  # (branch, rel_key, text)
        next_row_idx = conn.execute(
            "SELECT COALESCE(MAX(row_idx) + 1, 0) FROM chunks"
        ).fetchone()[0]

        if new_keys:
            print(f"Found {len(new_keys)} new document(s) to index:")
            for rel_key in new_keys:
                branch_name, filepath = current_docs[rel_key]
                print(f"  - [{branch_name}] {rel_key}")
                reader = PdfReader(str(filepath))
                full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

                start = 0
                while start < len(full_text):
                    end = start + chunk_size
                    text = full_text[start:end].strip()
                    if text:
                        pending_chunks.append((branch_name, rel_key, text))
                    start += chunk_size - overlap

        if pending_chunks:
            print(
                f"Embedding {len(pending_chunks)} chunk(s) in batches of {EMBED_BATCH_SIZE}..."
            )
            new_block = embed_texts_in_batches(
                [t for _, _, t in pending_chunks], batch_size=EMBED_BATCH_SIZE
            )

            for offset, (branch_name, rel_key, text) in enumerate(pending_chunks):
                row_idx = next_row_idx + offset
                new_rows.append((row_idx, branch_name, rel_key, text))

            conn.executemany(
                "INSERT INTO chunks (row_idx, branch, filename, text) VALUES (?, ?, ?, ?)",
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
        print(f"Sync complete! Total chunks in {DATA_DIR}: {final_count}\n")
        return final_count > 0


def load_branch_search_index() -> Tuple[Dict[str, List[Tuple[int, str]]], np.ndarray]:
    """
    Loads row pointers grouped by branch and memory-maps embeddings.npy.
    Returns: (branch_pointers, mmap_matrix)
    """
    if not DB_FILE.is_file() or not EMBEDDINGS_NPY.is_file():
        return {}, np.empty((0, 0), dtype=np.float32)

    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            "SELECT row_idx, branch, filename FROM chunks ORDER BY row_idx ASC"
        ).fetchall()

    if not rows:
        return {}, np.empty((0, 0), dtype=np.float32)

    mmap_matrix = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    if mmap_matrix.shape[0] != len(rows):
        raise ValueError(
            "Mismatch between SQLite chunks count and embeddings.npy row count."
        )

    branch_pointers: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for row_idx, branch, filename in rows:
        branch_pointers[branch].append((int(row_idx), filename))

    summary = ", ".join(f"{b}: {len(pts)}" for b, pts in sorted(branch_pointers.items()))
    print(
        f"Memory-mapped {len(rows)} vectors across branches ({summary}) in {DATA_DIR}.\n"
    )
    return dict(branch_pointers), mmap_matrix


def fetch_chunk_texts_by_indices(indices: List[int]) -> Dict[int, Tuple[str, str, str]]:
    if not indices or not DB_FILE.is_file():
        return {}
    unique_indices = [int(i) for i in set(indices)]
    placeholders = ",".join("?" for _ in unique_indices)
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            f"SELECT row_idx, branch, filename, text FROM chunks WHERE row_idx IN ({placeholders})",
            tuple(unique_indices),
        ).fetchall()
    return {row_idx: (branch, filename, text) for row_idx, branch, filename, text in rows}


def route_query_across_branches(
    query: str, branches: List[str]
) -> Dict[str, Optional[str]]:
    """Routes query to relevant branches and emits a focused sub-query per branch."""
    if not branches:
        return {}

    branch_list_str = ", ".join(branches)
    prompt = (
        f"Available branches: [{branch_list_str}]\n"
        f"User Query: {query}\n\n"
        "For each branch, decide if it should be searched. If yes, write a concise sub-query; "
        "if not relevant, write NONE.\n"
        "Return ONLY JSON mapping each branch name to either a sub-query string or null."
    )
    resp = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    routed: Dict[str, Optional[str]] = {b: None for b in branches}
    try:
        parsed = json.loads(resp["message"]["content"])
        for b in branches:
            val = parsed.get(b)
            if isinstance(val, str) and val.strip() and val.strip().upper() != "NONE":
                routed[b] = val.strip()
    except json.JSONDecodeError:
        return {b: query for b in branches}

    if all(v is None for v in routed.values()):
        return {b: query for b in branches}
    return routed


def search_single_branch(
    branch_name: str,
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    sub_query: str,
    top_k: int = 5,
) -> List[RetrievalHit]:
    if not pointers or mmap_matrix.size == 0:
        return []
    q_vec = embed_texts_in_batches([sub_query], batch_size=1)[0]
    row_indices = np.array([r_idx for r_idx, _ in pointers], dtype=np.int64)
    branch_vecs = mmap_matrix[row_indices]
    scores = branch_vecs @ q_vec

    k = min(top_k, len(scores))
    top_local = np.argpartition(scores, -k)[-k:]
    top_local = top_local[np.argsort(scores[top_local])[::-1]]

    selected_row_ids = [int(row_indices[i]) for i in top_local]
    chunks_map = fetch_chunk_texts_by_indices(selected_row_ids)

    hits: List[RetrievalHit] = []
    for local_i in top_local:
        r_idx = int(row_indices[local_i])
        if r_idx in chunks_map:
            b_name, fname, text = chunks_map[r_idx]
            hits.append(
                RetrievalHit(
                    row_idx=r_idx,
                    branch=b_name or branch_name,
                    filename=fname,
                    score=float(scores[local_i]),
                    text=text,
                )
            )
    return hits


def merge_and_rerank_rrf(
    branch_results: Dict[str, List[RetrievalHit]],
    top_k: int = 8,
    rrf_k: int = 60,
) -> List[RetrievalHit]:
    """Merges hits across branches using Reciprocal Rank Fusion (RRF)."""
    rrf_scores: Dict[int, float] = {}
    hit_by_row: Dict[int, RetrievalHit] = {}

    for hits in branch_results.values():
        for rank, hit in enumerate(hits, start=1):
            rrf_scores[hit.row_idx] = rrf_scores.get(hit.row_idx, 0.0) + 1.0 / (
                rrf_k + rank
            )
            if hit.row_idx not in hit_by_row:
                hit_by_row[hit.row_idx] = hit

    merged = [
        RetrievalHit(
            row_idx=row_idx,
            branch=hit_by_row[row_idx].branch,
            filename=hit_by_row[row_idx].filename,
            score=score,
            text=hit_by_row[row_idx].text,
        )
        for row_idx, score in rrf_scores.items()
    ]
    merged.sort(key=lambda h: h.score, reverse=True)
    return merged[:top_k]


def format_branch_context(merged_hits: List[RetrievalHit]) -> str:
    grouped = defaultdict(list)
    for h in merged_hits:
        grouped[(h.branch, h.filename)].append(h.text[:1200])

    blocks = []
    for (branch, fname), texts in grouped.items():
        joined = "\n...\n".join(texts)
        blocks.append(f"=== BRANCH: {branch} | FILE: {fname} ===\n{joined}")
    return "\n\n".join(blocks).strip()


def export_results_from_context(
    session_id: str,
    context_text: str,
    topic: str,
    active_branches: List[str],
) -> dict:
    """Exports structured JSON findings to RESULTS_FILE inside DATA_DIR."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(
        f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns
    )

    prompt = (
        "Summarize the verified multi-branch findings into a JSON object with keys:\n"
        '"topic", "branches_used", "key_findings", "source_citations".\n'
        "Ground strictly in the provided Multi-Branch Evidence and Recent Conversation.\n\n"
        f"Topic: {topic}\n"
        f"Active Branches: {active_branches}\n\n"
        f"Multi-Branch Evidence:\n{context_text}\n\n"
        f"Recent Conversation:\n{chat_summary}"
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    try:
        summary_obj = json.loads(response["message"]["content"])
    except json.JSONDecodeError:
        summary_obj = {"raw": response["message"]["content"]}

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session_id,
        "topic": topic,
        "branches_used": active_branches,
        "result": summary_obj,
    }

    existing = load_json_file(RESULTS_FILE, [])
    existing.append(record)
    save_json_file(RESULTS_FILE, existing, indent=2)
    return record


async def run_branched_rag_turn(
    branch_pointers: Dict[str, List[Tuple[int, str]]],
    mmap_matrix: np.ndarray,
    user_input: str,
    active_context: str,
    session_id: str,
    max_history_messages: int = 10,
) -> Tuple[str, str, List[str], dict]:
    routed = route_query_across_branches(user_input, list(branch_pointers.keys()))
    active_queries = {b: q for b, q in routed.items() if q is not None and b in branch_pointers}

    if active_queries:
        tasks = [
            asyncio.to_thread(
                search_single_branch,
                branch,
                branch_pointers[branch],
                mmap_matrix,
                sub_q,
                5,
            )
            for branch, sub_q in active_queries.items()
        ]
        results_list = await asyncio.gather(*tasks)
        branch_results = dict(zip(active_queries.keys(), results_list))
        merged_hits = merge_and_rerank_rrf(branch_results, top_k=8)
        if merged_hits:
            active_context = format_branch_context(merged_hits)
    else:
        merged_hits = []

    context_to_use = active_context if active_context else "No branch evidence available."
    turn_payload = (
        f"Multi-Branch Evidence Excerpts:\n{context_to_use}\n\nUser Question: {user_input}"
    )

    save_chat_message(session_id, "user", turn_payload)
    db_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + db_turns

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=messages,
        options={"temperature": 0.1},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    reply = response["message"]["content"]
    save_chat_message(session_id, "assistant", reply)

    meta = {
        "active_branches": list(active_queries.keys()),
        "merged_hits": len(merged_hits),
        "output_dir": str(DATA_DIR),
    }
    return reply, active_context, list(active_queries.keys()), meta


def main() -> None:
    while True:
        folder_input = (
            input("Enter folder path containing PDFs (subfolders = branches): ")
            .strip()
            .strip('"')
            .strip("'")
        )
        folder = Path(folder_input)
        if folder.is_dir():
            break
        print("Invalid folder path. Please try again.\n")

    if not sync_and_index_folder(folder):
        print("No valid PDF documents found.")
        raise SystemExit(1)

    branch_pointers, mapped_embeddings = load_branch_search_index()

    recent_sessions = list_recent_sessions(limit=5)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if recent_sessions:
        print("Recent chat sessions in SQLite:")
        for idx, (sid, last_ts, count) in enumerate(recent_sessions, start=1):
            print(f"  {idx}. {sid} ({count} msgs, last: {last_ts})")
        choice = input(
            "Enter session_id to resume, or press Enter for a new session: "
        ).strip()
        if choice:
            session_id = choice

    current_context = ""
    last_topic = ""
    last_branches: List[str] = list(branch_pointers.keys())

    print(
        f"\nActive session: {session_id}\n"
        f"Persisted artifacts folder: {DATA_DIR}\n"
        "Commands: '/export' to save JSON output | 'exit'\n"
    )

    while True:
        raw_input_text = input("You: ").strip()
        if not raw_input_text:
            continue
        if raw_input_text.lower() in ("exit", "quit"):
            break

        if raw_input_text.lower() == "/export":
            target_topic = last_topic or "Current multi-branch query"
            exported = export_results_from_context(
                session_id=session_id,
                context_text=current_context,
                topic=target_topic,
                active_branches=last_branches,
            )
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(exported, indent=2)}\n")
            continue

        last_topic = raw_input_text
        reply, current_context, used_branches, meta = asyncio.run(
            run_branched_rag_turn(
                branch_pointers=branch_pointers,
                mmap_matrix=mapped_embeddings,
                user_input=raw_input_text,
                active_context=current_context,
                session_id=session_id,
            )
        )
        if used_branches:
            last_branches = used_branches

        print(
            f"\nAssistant [branches={meta['active_branches']}, merged_hits={meta['merged_hits']}]:\n"
            f"{reply}\n"
        )


if __name__ == "__main__":
    main()