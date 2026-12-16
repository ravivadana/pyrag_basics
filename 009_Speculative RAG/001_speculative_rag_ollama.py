import asyncio
import json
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
DRAFT_MODEL = "llama3.2"
VERIFY_MODEL = "llama3.1"

EMBED_BATCH_SIZE = 24
OLLAMA_KEEP_ALIVE = "10m"
NUM_DRAFTS = 3
TOP_K_RETRIEVE = 9

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "speculative_results.json"

SYSTEM_PROMPT = (
    "You are a Speculative RAG assistant. "
    "Ground every claim strictly in the provided Speculative Evidence Excerpts and conversation history. "
    "Cite sources like [filename] and do NOT invent facts not present in the excerpts."
)


@dataclass
class RetrievalHit:
    row_idx: int
    source: str
    score: float
    text: str


@dataclass
class DraftCandidate:
    draft_id: int
    subset_sources: List[str]
    answer: str
    rationale: str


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


def build_draft_subsets(
    hits: List[RetrievalHit], num_drafts: int = NUM_DRAFTS
) -> List[List[RetrievalHit]]:
    """Partitions retrieved hits into distinct/overlapping subsets for speculative drafting."""
    if not hits:
        return []
    actual_drafts = min(num_drafts, len(hits))
    subsets: List[List[RetrievalHit]] = [[] for _ in range(actual_drafts)]

    # Round-robin primary assignment so each draft covers distinct evidence
    for idx, hit in enumerate(hits):
        subsets[idx % actual_drafts].append(hit)

    # Also include the #1 top hit in later subsets as a shared anchor if needed
    top_hit = hits[0]
    for s_idx in range(1, actual_drafts):
        if all(h.row_idx != top_hit.row_idx for h in subsets[s_idx]):
            subsets[s_idx].insert(0, top_hit)

    return [s for s in subsets if s]


def format_hits_context(hits: List[RetrievalHit]) -> str:
    grouped = defaultdict(list)
    for h in hits:
        grouped[h.source].append(h.text[:1400])
    return "".join(
        f"=== SOURCE: {src} ===\n" + "\n...\n".join(texts) + "\n\n"
        for src, texts in grouped.items()
    ).strip()


async def generate_single_draft(
    draft_id: int, query: str, subset_hits: List[RetrievalHit]
) -> DraftCandidate:
    """Uses the fast draft model to produce a speculative answer + rationale from a subset."""
    client = ollama.AsyncClient()
    subset_ctx = format_hits_context(subset_hits)
    sources = sorted({h.source for h in subset_hits})

    prompt = (
        "Draft a candidate answer using ONLY the provided Evidence Subset.\n"
        "Return ONLY valid JSON with keys: \"answer\", \"rationale\".\n"
        "Cite sources like [filename] and do not speculate beyond the subset.\n\n"
        f"Question: {query}\n\n"
        f"Evidence Subset:\n{subset_ctx}"
    )

    resp = await client.chat(
        model=DRAFT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a fast speculative RAG drafter. Output strictly valid JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        format="json",
        options={"temperature": 0.2},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    raw = (resp["message"]["content"] or "").strip()
    try:
        parsed = json.loads(raw)
        ans = str(parsed.get("answer", "")).strip()
        rat = str(parsed.get("rationale", "")).strip()
    except json.JSONDecodeError:
        ans = raw
        rat = "Parsed fallback from raw drafter output."

    return DraftCandidate(
        draft_id=draft_id,
        subset_sources=sources,
        answer=ans,
        rationale=rat,
    )


async def verify_and_synthesize(
    query: str,
    all_hits: List[RetrievalHit],
    drafts: List[DraftCandidate],
    history_messages: List[dict],
) -> Tuple[str, dict]:
    """Uses the verifier model to score speculative drafts and produce the final answer."""
    client = ollama.AsyncClient()
    full_evidence = format_hits_context(all_hits)

    drafts_block = "\n\n".join(
        f"--- Draft #{d.draft_id} (sources={d.subset_sources}) ---\n"
        f"Rationale: {d.rationale}\n"
        f"Answer: {d.answer}"
        for d in drafts
    )

    prompt = (
        "You are verifying speculative draft answers against the Full Retrieved Evidence.\n"
        "1. Score each draft on factual grounding (0-10) and completeness (0-10).\n"
        "2. Select or combine only claims well-supported by the Full Retrieved Evidence.\n"
        "3. Return ONLY valid JSON with keys:\n"
        '   "best_draft_id": int,\n'
        '   "scores": [{"draft_id": int, "grounding": int, "completeness": int, "note": str}],\n'
        '   "final_answer": str\n\n'
        f"User Question: {query}\n\n"
        f"Full Retrieved Evidence:\n{full_evidence[:4500]}\n\n"
        f"Speculative Drafts:\n{drafts_block}"
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history_messages[-4:]
    messages.append({"role": "user", "content": prompt})

    resp = await client.chat(
        model=VERIFY_MODEL,
        messages=messages,
        format="json",
        options={"temperature": 0.1},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    raw = (resp["message"]["content"] or "").strip()
    try:
        parsed = json.loads(raw)
        final_ans = str(parsed.get("final_answer", "")).strip()
        if not final_ans and drafts:
            final_ans = drafts[0].answer
        verification_meta = {
            "best_draft_id": parsed.get("best_draft_id", drafts[0].draft_id if drafts else None),
            "scores": parsed.get("scores", []),
        }
        return final_ans, verification_meta
    except json.JSONDecodeError:
        fallback_ans = drafts[0].answer if drafts else raw
        return fallback_ans, {"best_draft_id": drafts[0].draft_id if drafts else None, "scores": []}


def export_speculative_results(
    session_id: str,
    context_text: str,
    query: str,
    drafts: List[DraftCandidate],
    verification_meta: dict,
) -> dict:
    """Exports speculative drafts, verification scores, and final findings to RESULTS_FILE."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(
        f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns
    )

    prompt = (
        "Summarize the verified Speculative RAG answer into a JSON object with keys:\n"
        '"query", "summary", "selected_draft_id", "source_citations".\n'
        "Ground strictly in the provided Evidence and Recent Conversation.\n\n"
        f"Query: {query}\n"
        f"Verification Meta: {json.dumps(verification_meta)}\n\n"
        f"Evidence:\n{context_text}\n\n"
        f"Recent Conversation:\n{chat_summary}"
    )

    resp = ollama.chat(
        model=VERIFY_MODEL,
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
        "drafts_generated": [
            {
                "draft_id": d.draft_id,
                "subset_sources": d.subset_sources,
                "rationale": d.rationale,
                "answer": d.answer,
            }
            for d in drafts
        ],
        "verification": verification_meta,
        "result": summary_obj,
    }

    existing = load_json_file(RESULTS_FILE, [])
    existing.append(record)
    save_json_file(RESULTS_FILE, existing, indent=2)
    return record


async def run_speculative_rag_turn(
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    user_input: str,
    active_context: str,
    session_id: str,
    max_history_messages: int = 10,
) -> Tuple[str, str, List[DraftCandidate], dict, dict]:
    hits = await asyncio.to_thread(
        retrieve_top_hits, pointers, mmap_matrix, user_input, TOP_K_RETRIEVE
    )

    if hits:
        active_context = format_hits_context(hits)
        subsets = build_draft_subsets(hits, num_drafts=NUM_DRAFTS)
        drafts = list(
            await asyncio.gather(
                *(
                    generate_single_draft(idx + 1, user_input, sub_hits)
                    for idx, sub_hits in enumerate(subsets)
                )
            )
        )
    else:
        drafts = []

    context_to_use = active_context if active_context else "No relevant evidence found."
    turn_payload = (
        f"Speculative Evidence Excerpts:\n{context_to_use}\n\nUser Question: {user_input}"
    )

    save_chat_message(session_id, "user", turn_payload)
    db_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)

    if drafts:
        reply, verification_meta = await verify_and_synthesize(
            query=user_input,
            all_hits=hits,
            drafts=drafts,
            history_messages=db_turns,
        )
    else:
        client = ollama.AsyncClient()
        resp = await client.chat(
            model=VERIFY_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + db_turns,
            options={"temperature": 0.1},
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        reply = resp["message"]["content"] or ""
        verification_meta = {"best_draft_id": None, "scores": []}

    save_chat_message(session_id, "assistant", reply)

    meta = {
        "retrieved_hits": len(hits),
        "drafts_count": len(drafts),
        "best_draft_id": verification_meta.get("best_draft_id"),
        "output_dir": str(DATA_DIR),
    }
    return reply, active_context, drafts, verification_meta, meta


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
    last_drafts: List[DraftCandidate] = []
    last_verification: dict = {"best_draft_id": None, "scores": []}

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
            target_query = last_query or "Current speculative query"
            exported = export_speculative_results(
                session_id=session_id,
                context_text=current_context,
                query=target_query,
                drafts=last_drafts,
                verification_meta=last_verification,
            )
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(exported, indent=2)}\n")
            continue

        last_query = raw_input_text
        reply, current_context, drafts, verification_meta, meta = asyncio.run(
            run_speculative_rag_turn(
                pointers=index_pointers,
                mmap_matrix=mapped_embeddings,
                user_input=raw_input_text,
                active_context=current_context,
                session_id=session_id,
            )
        )
        last_drafts = drafts
        last_verification = verification_meta

        print(
            f"\nAssistant [hits={meta['retrieved_hits']}, drafts={meta['drafts_count']}, "
            f"best_draft={meta['best_draft_id']}]:\n{reply}\n"
        )


if __name__ == "__main__":
    main()