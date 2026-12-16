import asyncio
import json
import math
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

StrategyType = Literal["NO_RAG", "SINGLE_HOP", "MULTI_HOP"]

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.1"
EMBED_BATCH_SIZE = 24
OLLAMA_KEEP_ALIVE = "10m"

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "adaptive_results.json"

SYSTEM_PROMPT = (
    "You are an Adaptive RAG assistant. "
    "Ground every claim strictly in the provided Adaptive Evidence Excerpts and conversation history "
    "whenever retrieval is used. Cite sources like [source_name] and do NOT invent facts."
)


@dataclass
class RetrievalHit:
    row_idx: int
    source: str
    score: float
    text: str


@dataclass
class AdaptivePlan:
    strategy: StrategyType
    top_k: int
    hops: int
    sub_queries: List[str]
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
    text: str, source: str, chunk_size: int = 400, overlap: int = 50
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
    folder_path: Path, chunk_size: int = 400, overlap: int = 50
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


def sync_and_index_documents(
    documents: List[Dict[str, str]], chunk_size: int = 400, overlap: int = 50
) -> bool:
    """Indexes in-memory {'source': ..., 'text': ...} docs into DB_FILE and EMBEDDINGS_NPY."""
    ensure_data_dir()
    pending_chunks: List[Tuple[str, str]] = []
    for doc in documents:
        pending_chunks.extend(
            chunk_text_blocks(
                text=doc["text"],
                source=doc["source"],
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )
    if not pending_chunks:
        return False

    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)
        existing_sources = {
            row[0]
            for row in conn.execute("SELECT DISTINCT filename FROM chunks").fetchall()
        }
        new_chunks = [
            (src, txt) for src, txt in pending_chunks if src not in existing_sources
        ]
        if not new_chunks:
            return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0

        matrix = load_existing_matrix()
        new_block = embed_texts_in_batches(
            [t for _, t in new_chunks], batch_size=EMBED_BATCH_SIZE
        )
        next_row_idx = conn.execute(
            "SELECT COALESCE(MAX(row_idx) + 1, 0) FROM chunks"
        ).fetchone()[0]
        rows = [
            (next_row_idx + i, src, txt) for i, (src, txt) in enumerate(new_chunks)
        ]
        conn.executemany(
            "INSERT INTO chunks (row_idx, filename, text) VALUES (?, ?, ?)", rows
        )
        conn.commit()

        matrix = (
            new_block
            if matrix.size == 0
            else np.vstack([matrix, new_block])
        )
        normalize_rows_in_place(matrix)
        np.save(EMBEDDINGS_NPY, matrix)
        return True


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


def search_vector_store(
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    query_text: str,
    top_k: int = 3,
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


async def classify_and_plan(query: str) -> AdaptivePlan:
    """Classifies query complexity and selects NO_RAG, SINGLE_HOP, or MULTI_HOP."""
    client = ollama.AsyncClient()
    prompt = (
        "Classify the user query for an Adaptive RAG system and return ONLY valid JSON.\n"
        "Choose strategy from:\n"
        "- NO_RAG: general/conceptual question not needing internal docs (top_k=0, hops=0)\n"
        "- SINGLE_HOP: direct lookup or single-topic question (top_k=3, hops=1)\n"
        "- MULTI_HOP: multi-part, comparative, or causal question needing multiple lookups (top_k=6, hops=2)\n\n"
        'JSON schema: {"strategy":"NO_RAG|SINGLE_HOP|MULTI_HOP","top_k":3,"hops":1,"sub_queries":["..."],"reason":"..."}\n'
        f"Query: {query}"
    )

    resp = await client.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an adaptive query planner. Output only JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    raw = (resp["message"]["content"] or "").strip()

    try:
        start = raw.find("{")
        end = raw.rfind("}")
        parsed = json.loads(raw[start : end + 1] if start != -1 and end != -1 else raw)
        strategy: StrategyType = parsed.get("strategy", "SINGLE_HOP")
        if strategy not in ("NO_RAG", "SINGLE_HOP", "MULTI_HOP"):
            strategy = "SINGLE_HOP"

        default_k = 0 if strategy == "NO_RAG" else (6 if strategy == "MULTI_HOP" else 3)
        default_hops = 0 if strategy == "NO_RAG" else (2 if strategy == "MULTI_HOP" else 1)

        top_k = int(parsed.get("top_k", default_k))
        hops = int(parsed.get("hops", default_hops))
        sub_queries = parsed.get("sub_queries") or (
            [query] if strategy != "NO_RAG" else []
        )
        sub_queries = [str(q) for q in sub_queries if str(q).strip()] or (
            [query] if strategy != "NO_RAG" else []
        )
        reason = str(parsed.get("reason", ""))
        return AdaptivePlan(
            strategy=strategy,
            top_k=max(0, top_k),
            hops=max(0, hops),
            sub_queries=sub_queries,
            reason=reason,
        )
    except Exception:
        return AdaptivePlan(
            strategy="SINGLE_HOP",
            top_k=3,
            hops=1,
            sub_queries=[query],
            reason="Fallback to SINGLE_HOP",
        )


async def retrieve_adaptive(
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    plan: AdaptivePlan,
) -> List[RetrievalHit]:
    """Executes single-hop or iterative multi-hop retrieval against persisted vectors."""
    if plan.strategy == "NO_RAG" or plan.top_k == 0:
        return []

    client = ollama.AsyncClient()
    collected: Dict[int, RetrievalHit] = {}
    queries_to_run = list(plan.sub_queries)

    for hop in range(max(1, plan.hops)):
        per_query_k = max(2, math.ceil(plan.top_k / max(1, len(queries_to_run))))
        hop_texts: List[str] = []

        for q in queries_to_run:
            hits = await asyncio.to_thread(
                search_vector_store, pointers, mmap_matrix, q, per_query_k
            )
            for h in hits:
                existing = collected.get(h.row_idx)
                if existing is None or h.score > existing.score:
                    collected[h.row_idx] = h
                hop_texts.append(h.text)

        if hop + 1 < plan.hops and hop_texts:
            follow_up_prompt = (
                f"Original query: {plan.sub_queries[0]}\n"
                f"Evidence so far:\n{chr(10).join(hop_texts[:3])}\n\n"
                "Write ONE concise follow-up search query to find any missing details."
            )
            fu_resp = await client.chat(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": follow_up_prompt}],
                options={"temperature": 0},
                keep_alive=OLLAMA_KEEP_ALIVE,
            )
            next_q = (fu_resp["message"]["content"] or "").strip()
            if next_q:
                queries_to_run = [next_q]

    ranked = sorted(collected.values(), key=lambda h: h.score, reverse=True)
    return ranked[: plan.top_k]


def format_adaptive_context(hits: List[RetrievalHit]) -> str:
    grouped = defaultdict(list)
    for h in hits:
        grouped[h.source].append(h.text[:1200])
    return "".join(
        f"=== SOURCE: {src} ===\n" + "\n...\n".join(texts) + "\n\n"
        for src, texts in grouped.items()
    ).strip()


def export_adaptive_results(
    session_id: str,
    context_text: str,
    query: str,
    plan: Optional[AdaptivePlan],
) -> dict:
    """Exports structured JSON results to RESULTS_FILE inside DATA_DIR."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(
        f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns
    )

    prompt = (
        "Summarize the answer and adaptive retrieval plan into a JSON object with keys:\n"
        '"query", "strategy", "summary", "source_citations".\n'
        "Ground strictly in the provided Adaptive Evidence and Recent Conversation.\n\n"
        f"Query: {query}\n"
        f"Plan: {plan.strategy if plan else 'UNKNOWN'} (top_k={plan.top_k if plan else 0}, hops={plan.hops if plan else 0})\n\n"
        f"Adaptive Evidence:\n{context_text}\n\n"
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
        parsed = json.loads(resp["message"]["content"])
    except json.JSONDecodeError:
        parsed = {"raw": resp["message"]["content"]}

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_id": session_id,
        "query": query,
        "plan": {
            "strategy": plan.strategy if plan else None,
            "top_k": plan.top_k if plan else None,
            "hops": plan.hops if plan else None,
            "sub_queries": plan.sub_queries if plan else [],
            "reason": plan.reason if plan else "",
        },
        "result": parsed,
    }

    existing = load_json_file(RESULTS_FILE, [])
    existing.append(record)
    save_json_file(RESULTS_FILE, existing, indent=2)
    return record


async def run_adaptive_rag_turn(
    pointers: List[Tuple[int, str]],
    mmap_matrix: np.ndarray,
    user_input: str,
    active_context: str,
    session_id: str,
    max_history_messages: int = 10,
) -> Tuple[str, str, AdaptivePlan, dict]:
    plan = await classify_and_plan(user_input)
    hits = await retrieve_adaptive(pointers, mmap_matrix, plan)

    if hits:
        active_context = format_adaptive_context(hits)

    if plan.strategy == "NO_RAG" or not hits:
        turn_payload = user_input
    else:
        turn_payload = (
            f"Adaptive Evidence Excerpts:\n{active_context}\n\nUser Question: {user_input}"
        )

    save_chat_message(session_id, "user", turn_payload)
    db_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + db_turns

    client = ollama.AsyncClient()
    temp = 0.2 if (plan.strategy == "NO_RAG" or not hits) else 0.1
    resp = await client.chat(
        model=CHAT_MODEL,
        messages=messages,
        options={"temperature": temp},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    reply = resp["message"]["content"] or ""
    save_chat_message(session_id, "assistant", reply)

    meta = {
        "strategy": plan.strategy,
        "top_k": plan.top_k,
        "hops": plan.hops,
        "hits_count": len(hits),
        "output_dir": str(DATA_DIR),
    }
    return reply, active_context, plan, meta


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
    last_plan: Optional[AdaptivePlan] = None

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
            target_query = last_query or "Current adaptive query"
            exported = export_adaptive_results(
                session_id=session_id,
                context_text=current_context,
                query=target_query,
                plan=last_plan,
            )
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(exported, indent=2)}\n")
            continue

        last_query = raw_input_text
        reply, current_context, plan, meta = asyncio.run(
            run_adaptive_rag_turn(
                pointers=index_pointers,
                mmap_matrix=mapped_embeddings,
                user_input=raw_input_text,
                active_context=current_context,
                session_id=session_id,
            )
        )
        last_plan = plan

        print(
            f"\nAssistant [strategy={meta['strategy']}, top_k={meta['top_k']}, "
            f"hops={meta['hops']}, hits={meta['hits_count']}]:\n{reply}\n"
        )


if __name__ == "__main__":
    main()