import asyncio
import json
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import ollama
from pypdf import PdfReader

CorrectiveAction = Literal["CORRECT", "AMBIGUOUS", "INCORRECT"]

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.1"

EMBED_BATCH_SIZE = 24
OLLAMA_KEEP_ALIVE = "10m"
TOP_K_RETRIEVE = 6
RELEVANCE_THRESHOLD = 0.25

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "corrective_results.json"

SYSTEM_PROMPT = (
    "You are a Corrective RAG assistant. "
    "Ground every claim strictly in the provided Corrective Evidence Excerpts and conversation history. "
    "Cite sources like [filename] and do NOT invent facts not present in the excerpts."
)


@dataclass
class RetrievalHit:
    row_idx: int
    source: str
    score: float
    text: str
    relevant: bool = True


@dataclass
class CorrectiveEvaluation:
    action: CorrectiveAction
    rewritten_query: str
    relevant_hits: List[RetrievalHit]
    reason: str = ""


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(conn: sqlite3.Connection) -> None:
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


def chunk_text_blocks(
    text: str, source: str, chunk_size: int = 800, overlap: int = 120
) -> List[Tuple[str, str]]:
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks: List[Tuple[str, str]] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append((source, " ".join(window)))
        if start + chunk_size >= len(words):
            break
    return chunks


def sync_and_index_folder(
    folder_path: Path, chunk_size: int = 800, overlap: int = 120
) -> bool:
    """Incrementally syncs PDFs into SQLite chunks.db and embeddings.npy."""
    ensure_data_dir()

    current_pdfs = {
        f.name
        for f in folder_path.iterdir()
        if f.is_file() and f.suffix.lower() == ".pdf"
    }

    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)

        indexed_pdfs = {
            row[0]
            for row in conn.execute("SELECT DISTINCT filename FROM chunks").fetchall()
        }
        removed_pdfs = indexed_pdfs - current_pdfs
        new_pdfs = sorted(current_pdfs - indexed_pdfs)

        total_rows = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if not new_pdfs and not removed_pdfs:
            if total_rows > 0 and EMBEDDINGS_NPY.is_file():
                print(f"All documents are already up to date in {DATA_DIR}.\n")
                return True
            print("No chunks indexed yet.\n")
            return False

        matrix = load_existing_matrix()

        if removed_pdfs:
            print(f"Removing {len(removed_pdfs)} deleted document(s) from chunks...")
            placeholders = ",".join("?" for _ in removed_pdfs)
            conn.execute(
                f"DELETE FROM chunks WHERE filename IN ({placeholders})",
                tuple(removed_pdfs),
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
                    "UPDATE chunks SET row_idx = ? WHERE row_idx = ?",
                    (new_idx, old_idx),
                )
            conn.commit()

        pending_chunks: List[Tuple[str, str]] = []
        if new_pdfs:
            print(f"Found {len(new_pdfs)} new document(s) to index: {', '.join(new_pdfs)}")
            for filename in new_pdfs:
                filepath = folder_path / filename
                reader = PdfReader(str(filepath))
                full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
                pending_chunks.extend(
                    chunk_text_blocks(
                        text=full_text,
                        source=filename,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                )

        if pending_chunks:
            print(
                f"Embedding {len(pending_chunks)} chunk(s) in batches of {EMBED_BATCH_SIZE}..."
            )
            new_block = embed_texts_in_batches(
                [t for _, t in pending_chunks], batch_size=EMBED_BATCH_SIZE
            )

            next_row_idx = conn.execute(
                "SELECT COALESCE(MAX(row_idx) + 1, 0) FROM chunks"
            ).fetchone()[0]
            new_rows = [
                (next_row_idx + offset, fname, text)
                for offset, (fname, text) in enumerate(pending_chunks)
            ]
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
        print(f"Sync complete! Total chunks in {DATA_DIR}: {final_count}\n")
        return final_count > 0


def load_search_index() -> Tuple[List[Tuple[int, str]], np.ndarray]:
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
        raise ValueError(
            "Mismatch between SQLite chunks count and embeddings.npy row count."
        )

    print(
        f"Memory-mapped {len(pointers)} vectors (shape: {mmap_matrix.shape}) in {DATA_DIR}.\n"
    )
    return [(int(r), f) for r, f in pointers], mmap_matrix


def fetch_chunk_texts_by_indices(indices: List[int]) -> Dict[int, Tuple[str, str]]:
    if not indices or not DB_FILE.is_file():
        return {}
    unique_indices = [int(i) for i in set(indices)]
    placeholders = ",".join("?" for _ in unique_indices)
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            f"SELECT row_idx, filename, text FROM chunks WHERE row_idx IN ({placeholders})",
            tuple(unique_indices),
        ).fetchall()
    return {int(row_idx): (filename, text) for row_idx, filename, text in rows}


def retrieve_top_hits(
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    query_text: str,
    top_k: int = TOP_K_RETRIEVE,
) -> List[RetrievalHit]:
    if not pointers or mmap_matrix.size == 0 or top_k <= 0:
        return []
    q_vec = embed_texts_in_batches([query_text], batch_size=1)[0]
    scores = mmap_matrix @ q_vec

    k = min(top_k, len(scores))
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    chunks_map = fetch_chunk_texts_by_indices([int(i) for i in top_indices])

    hits: List[RetrievalHit] = []
    for idx in top_indices:
        r_idx = int(idx)
        if r_idx in chunks_map:
            fname, text = chunks_map[r_idx]
            hits.append(
                RetrievalHit(
                    row_idx=r_idx,
                    source=fname,
                    score=float(scores[r_idx]),
                    text=text,
                )
            )
    return hits


async def grade_single_chunk(query: str, hit: RetrievalHit) -> RetrievalHit:
    """Grades whether a single retrieved chunk is relevant to the query."""
    if hit.score < RELEVANCE_THRESHOLD:
        return RetrievalHit(
            row_idx=hit.row_idx,
            source=hit.source,
            score=hit.score,
            text=hit.text,
            relevant=False,
        )

    client = ollama.AsyncClient()
    prompt = (
        "Assess whether the retrieved chunk contains relevant information to answer the user query.\n"
        "Return ONLY valid JSON: {\"relevant\": true/false, \"reason\": \"short explanation\"}\n\n"
        f"User Query: {query}\n"
        f"Source: {hit.source}\n"
        f"Chunk:\n{hit.text[:1500]}"
    )

    resp = await client.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a strict retrieval evaluator for Corrective RAG. Output only JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        format="json",
        options={"temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    raw = (resp["message"]["content"] or "").strip()
    try:
        parsed = json.loads(raw)
        is_rel = bool(parsed.get("relevant", False))
    except json.JSONDecodeError:
        is_rel = hit.score >= RELEVANCE_THRESHOLD

    return RetrievalHit(
        row_idx=hit.row_idx,
        source=hit.source,
        score=hit.score,
        text=hit.text,
        relevant=is_rel,
    )


async def rewrite_search_query(query: str, reason: str) -> str:
    """Rewrites a query into clean search keywords when retrieval is ambiguous or incorrect."""
    client = ollama.AsyncClient()
    prompt = (
        "Rewrite the user query into a concise, standalone search query with key entities, "
        "terms, and concepts to improve document retrieval.\n"
        "Return ONLY the rewritten search query text with no quotes or explanation.\n\n"
        f"Original Query: {query}\n"
        f"Retrieval Diagnosis: {reason}"
    )
    resp = await client.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    rewritten = (resp["message"]["content"] or "").strip().strip('"').strip("'")
    return rewritten or query


async def evaluate_and_correct_retrieval(
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    query: str,
    initial_hits: List[RetrievalHit],
) -> CorrectiveEvaluation:
    """Grades hits and applies CORRECT / AMBIGUOUS / INCORRECT corrective actions."""
    graded = list(
        await asyncio.gather(*(grade_single_chunk(query, h) for h in initial_hits))
    )
    relevant_hits = [h for h in graded if h.relevant]
    total = len(graded)
    rel_count = len(relevant_hits)

    if total == 0 or rel_count == 0:
        action: CorrectiveAction = "INCORRECT"
        reason = "No retrieved chunks passed relevance grading."
    elif rel_count / total >= 0.5:
        action = "CORRECT"
        reason = f"{rel_count}/{total} retrieved chunks were relevant."
    else:
        action = "AMBIGUOUS"
        reason = f"Only {rel_count}/{total} retrieved chunks were relevant; running corrective re-search."

    rewritten_query = query
    if action in ("AMBIGUOUS", "INCORRECT"):
        rewritten_query = await rewrite_search_query(query, reason)
        extra_hits = await asyncio.to_thread(
            retrieve_top_hits, pointers, mmap_matrix, rewritten_query, TOP_K_RETRIEVE
        )
        extra_graded = list(
            await asyncio.gather(
                *(grade_single_chunk(query, h) for h in extra_hits)
            )
        )
        extra_relevant = [h for h in extra_graded if h.relevant]

        by_row: Dict[int, RetrievalHit] = {h.row_idx: h for h in relevant_hits}
        for h in extra_relevant:
            if h.row_idx not in by_row or h.score > by_row[h.row_idx].score:
                by_row[h.row_idx] = h

        relevant_hits = sorted(
            by_row.values(), key=lambda h: h.score, reverse=True
        )[:TOP_K_RETRIEVE]

    return CorrectiveEvaluation(
        action=action,
        rewritten_query=rewritten_query,
        relevant_hits=relevant_hits,
        reason=reason,
    )


def format_corrective_context(hits: List[RetrievalHit]) -> str:
    grouped = defaultdict(list)
    for h in hits:
        grouped[h.source].append(h.text[:1400])
    return "".join(
        f"=== SOURCE: {src} ===\n" + "\n...\n".join(texts) + "\n\n"
        for src, texts in grouped.items()
    ).strip()


def export_corrective_results(
    session_id: str,
    context_text: str,
    query: str,
    evaluation: Optional[CorrectiveEvaluation],
) -> dict:
    """Exports corrective action, rewritten query, and grounded findings to RESULTS_FILE."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(
        f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns
    )

    prompt = (
        "Summarize the verified Corrective RAG findings into a JSON object with keys:\n"
        '"query", "corrective_action", "summary", "source_citations".\n'
        "Ground strictly in the provided Evidence and Recent Conversation.\n\n"
        f"Query: {query}\n"
        f"Corrective Action: {evaluation.action if evaluation else 'UNKNOWN'}\n"
        f"Rewritten Query: {evaluation.rewritten_query if evaluation else query}\n\n"
        f"Evidence:\n{context_text}\n\n"
        f"Recent Conversation:\n{chat_summary}"
    )

    resp = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    try:
        summary_obj = json.loads(resp["message"]["content"])
    except json.JSONDecodeError:
        summary_obj = {"raw": resp["message"]["content"]}

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session_id,
        "query": query,
        "corrective_evaluation": {
            "action": evaluation.action if evaluation else None,
            "rewritten_query": evaluation.rewritten_query if evaluation else None,
            "relevant_chunks": len(evaluation.relevant_hits) if evaluation else 0,
            "reason": evaluation.reason if evaluation else "",
        },
        "result": summary_obj,
    }

    existing = load_json_file(RESULTS_FILE, [])
    existing.append(record)
    save_json_file(RESULTS_FILE, existing, indent=2)
    return record


async def run_corrective_rag_turn(
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    user_input: str,
    active_context: str,
    session_id: str,
    max_history_messages: int = 10,
) -> Tuple[str, str, CorrectiveEvaluation, dict]:
    initial_hits = await asyncio.to_thread(
        retrieve_top_hits, pointers, mmap_matrix, user_input, TOP_K_RETRIEVE
    )
    evaluation = await evaluate_and_correct_retrieval(
        pointers=pointers,
        mmap_matrix=mmap_matrix,
        query=user_input,
        initial_hits=initial_hits,
    )

    if evaluation.relevant_hits:
        active_context = format_corrective_context(evaluation.relevant_hits)
    elif evaluation.action == "INCORRECT":
        active_context = ""

    context_to_use = (
        active_context
        if active_context
        else "No verified relevant document excerpts found after corrective evaluation."
    )
    turn_payload = (
        f"Corrective Evidence Excerpts (action={evaluation.action}):\n{context_to_use}\n\n"
        f"User Question: {user_input}"
    )

    save_chat_message(session_id, "user", turn_payload)
    db_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + db_turns

    client = ollama.AsyncClient()
    resp = await client.chat(
        model=CHAT_MODEL,
        messages=messages,
        options={"temperature": 0.1},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    reply = resp["message"]["content"] or ""
    save_chat_message(session_id, "assistant", reply)

    meta = {
        "action": evaluation.action,
        "relevant_chunks": len(evaluation.relevant_hits),
        "rewritten_query": evaluation.rewritten_query,
        "output_dir": str(DATA_DIR),
    }
    return reply, active_context, evaluation, meta


def main() -> None:
    while True:
        folder_input = (
            input("Enter folder path containing PDFs: ").strip().strip('"').strip("'")
        )
        folder = Path(folder_input)
        if folder.is_dir():
            break
        print("Invalid folder path. Please try again.\n")

    if not sync_and_index_folder(folder):
        print("No valid PDF documents found.")
        raise SystemExit(1)

    index_pointers, mapped_embeddings = load_search_index()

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
    last_query = ""
    last_eval: Optional[CorrectiveEvaluation] = None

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
            target_query = last_query or "Current corrective query"
            exported = export_corrective_results(
                session_id=session_id,
                context_text=current_context,
                query=target_query,
                evaluation=last_eval,
            )
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(exported, indent=2)}\n")
            continue

        last_query = raw_input_text
        reply, current_context, evaluation, meta = asyncio.run(
            run_corrective_rag_turn(
                pointers=index_pointers,
                mmap_matrix=mapped_embeddings,
                user_input=raw_input_text,
                active_context=current_context,
                session_id=session_id,
            )
        )
        last_eval = evaluation

        print(
            f"\nAssistant [action={meta['action']}, relevant_chunks={meta['relevant_chunks']}, "
            f"rewritten_query={meta['rewritten_query']!r}]:\n{reply}\n"
        )


if __name__ == "__main__":
    main()