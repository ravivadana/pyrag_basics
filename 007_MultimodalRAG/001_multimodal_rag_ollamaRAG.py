import asyncio
import json
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
VLM_MODEL = "llama3.2-vision"
EMBED_BATCH_SIZE = 24
OLLAMA_KEEP_ALIVE = "10m"

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
SCRIPT_STEM = SCRIPT_PATH.stem

DATA_DIR = SCRIPT_DIR / "outputs" / SCRIPT_STEM
DB_FILE = DATA_DIR / "chunks.db"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
RESULTS_FILE = DATA_DIR / "multimodal_results.json"

SYSTEM_PROMPT = (
    "You are a Multimodal RAG assistant. "
    "Ground every claim strictly in the provided Multimodal Evidence Excerpts, attached images, "
    "and conversation history. Cite exact sources and modalities (e.g., [q4_deck.pdf, text], "
    "[latency_p99.png, image]) and do NOT invent facts."
)


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(conn: sqlite3.Connection) -> None:
    """Creates multimodal items/chunks and chat_memory tables."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS items (
            row_idx INTEGER PRIMARY KEY,
            item_key TEXT NOT NULL UNIQUE,
            modality TEXT NOT NULL,
            source TEXT NOT NULL,
            media_path TEXT,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_modality ON items(modality)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_source ON items(source)")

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
        print(f"  Embedded batch {idx}: {done}/{total} items")

    elapsed = time.perf_counter() - start_time
    print(f"Finished embedding {total} items in {elapsed:.2f}s.")
    return np.vstack(all_vecs).astype(np.float32, copy=False)


def chunk_text_blocks(
    text: str,
    source: str,
    modality: str = "text",
    chunk_size: int = 400,
    overlap: int = 50,
    media_path: Optional[str] = None,
) -> List[Tuple[str, str, str, Optional[str], str]]:
    """Returns tuples of (item_key, modality, source, media_path, content)."""
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    out = []
    idx = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        item_key = f"{modality}:{source}:c{idx}"
        out.append((item_key, modality, source, media_path, " ".join(window)))
        idx += 1
        if start + chunk_size >= len(words):
            break
    return out


def caption_image_sync(image_path: str, source: str) -> Tuple[str, str, str, str, str]:
    """Generates a searchable caption/OCR summary for an image via local VLM."""
    path = Path(image_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    resp = ollama.chat(
        model=VLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Describe this image/chart/diagram in detail for a search index. "
                    "Include any visible numbers, labels, timestamps, trends, or errors."
                ),
                "images": [str(path)],
            }
        ],
        options={"temperature": 0},
        keep_alive=OLLAMA_KEEP_ALIVE,
    )
    caption = resp["message"]["content"] or ""
    item_key = f"image:{source}:{path.name}"
    return (
        item_key,
        "image",
        source,
        str(path),
        f"[Image: {path.name}] {caption}",
    )


def build_asset_key(asset: Dict[str, Any]) -> str:
    modality = asset["modality"]
    source = asset["source"]
    if modality == "image":
        p_name = Path(asset["image_path"]).name
        return f"image:{source}:{p_name}"
    return f"{modality}:{source}"


def sync_and_index_assets(
    assets: List[Dict[str, Any]], chunk_size: int = 400, overlap: int = 50
) -> bool:
    """Incrementally syncs text, table, PDF, and image assets into SQLite and embeddings.npy."""
    ensure_data_dir()

    # Map prefix/key -> asset so updates or removals stay in sync
    desired_prefixes: Dict[str, Dict[str, Any]] = {}
    for asset in assets:
        key = build_asset_key(asset)
        desired_prefixes[key] = asset

    with sqlite3.connect(DB_FILE) as conn:
        init_db(conn)

        existing_rows = conn.execute(
            "SELECT row_idx, item_key FROM items ORDER BY row_idx ASC"
        ).fetchall()

        def belongs_to_desired(item_key: str) -> bool:
            if item_key in desired_prefixes:
                return True
            # Chunked items have keys like "text:<source>:c0" or "table:<source>:c0"
            for prefix in desired_prefixes:
                if item_key.startswith(prefix + ":c"):
                    return True
            return False

        keep_row_indices = [
            int(r_idx) for r_idx, i_key in existing_rows if belongs_to_desired(i_key)
        ]
        removed_row_indices = [
            int(r_idx) for r_idx, i_key in existing_rows if not belongs_to_desired(i_key)
        ]

        matrix = load_existing_matrix()
        existing_keys = {i_key for _, i_key in existing_rows}

        # Determine which assets are new (not yet represented in DB)
        new_assets: List[Dict[str, Any]] = []
        for prefix, asset in desired_prefixes.items():
            already_present = (prefix in existing_keys) or any(
                k.startswith(prefix + ":c") for k in existing_keys
            )
            if not already_present:
                new_assets.append(asset)

        total_rows = len(existing_rows)
        if not new_assets and not removed_row_indices:
            if total_rows > 0 and EMBEDDINGS_NPY.is_file():
                print(f"All multimodal assets are already up to date in {DATA_DIR}.\n")
                return True
            print("No multimodal items indexed yet.\n")
            return False

        if removed_row_indices:
            placeholders = ",".join("?" for _ in removed_row_indices)
            conn.execute(
                f"DELETE FROM items WHERE row_idx IN ({placeholders})",
                tuple(removed_row_indices),
            )
            if matrix.size > 0:
                matrix = (
                    matrix[keep_row_indices]
                    if keep_row_indices
                    else np.empty((0, matrix.shape[1]), dtype=np.float32)
                )
            remaining_rows = conn.execute(
                "SELECT row_idx FROM items ORDER BY row_idx ASC"
            ).fetchall()
            for new_i, (old_i,) in enumerate(remaining_rows):
                conn.execute(
                    "UPDATE items SET row_idx = ? WHERE row_idx = ?", (new_i, old_i)
                )
            conn.commit()

        pending_records: List[Tuple[str, str, str, Optional[str], str]] = []
        for asset in new_assets:
            modality = asset["modality"]
            source = asset["source"]
            if modality == "text":
                pending_records.extend(
                    chunk_text_blocks(
                        text=asset["text"],
                        source=source,
                        modality="text",
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                )
            elif modality == "table":
                pending_records.extend(
                    chunk_text_blocks(
                        text=asset["table_text"],
                        source=source,
                        modality="table",
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                )
            elif modality == "pdf":
                reader = PdfReader(str(asset["pdf_path"]))
                full_text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                )
                pending_records.extend(
                    chunk_text_blocks(
                        text=full_text,
                        source=source,
                        modality="text",
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                )
            elif modality == "image":
                print(f"  Captioning image via {VLM_MODEL}: {asset['image_path']}")
                pending_records.append(
                    caption_image_sync(asset["image_path"], source=source)
                )
            else:
                raise ValueError(f"Unsupported modality: {modality}")

        if pending_records:
            print(
                f"Embedding {len(pending_records)} multimodal item(s) in batches of {EMBED_BATCH_SIZE}..."
            )
            new_block = embed_texts_in_batches(
                [rec[4] for rec in pending_records], batch_size=EMBED_BATCH_SIZE
            )

            next_row_idx = conn.execute(
                "SELECT COALESCE(MAX(row_idx) + 1, 0) FROM items"
            ).fetchone()[0]
            rows_to_insert = [
                (next_row_idx + offset, item_key, modality, source, media_path, content)
                for offset, (item_key, modality, source, media_path, content) in enumerate(
                    pending_records
                )
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO items (row_idx, item_key, modality, source, media_path, text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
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

        final_count = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        print(f"Sync complete! Total indexed items in {DATA_DIR}: {final_count}\n")
        return final_count > 0


def load_search_index() -> Tuple[List[Tuple[int, str, str, Optional[str]]], np.ndarray]:
    if not DB_FILE.is_file() or not EMBEDDINGS_NPY.is_file():
        return [], np.empty((0, 0), dtype=np.float32)

    with sqlite3.connect(DB_FILE) as conn:
        pointers = conn.execute(
            "SELECT row_idx, modality, source, media_path FROM items ORDER BY row_idx ASC"
        ).fetchall()

    if not pointers:
        return [], np.empty((0, 0), dtype=np.float32)

    mmap_matrix = np.load(EMBEDDINGS_NPY, mmap_mode="r")
    if mmap_matrix.shape[0] != len(pointers):
        raise ValueError(
            "Mismatch between SQLite items count and embeddings.npy row count."
        )

    print(
        f"Memory-mapped {len(pointers)} multimodal vectors (shape: {mmap_matrix.shape}) in {DATA_DIR}.\n"
    )
    return [(int(r), m, s, mp) for r, m, s, mp in pointers], mmap_matrix


def fetch_items_by_indices(indices: List[int]) -> Dict[int, Tuple[str, str, Optional[str], str]]:
    if not indices or not DB_FILE.is_file():
        return {}
    unique_indices = [int(i) for i in set(indices)]
    placeholders = ",".join("?" for _ in unique_indices)
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            f"SELECT row_idx, modality, source, media_path, text FROM items WHERE row_idx IN ({placeholders})",
            tuple(unique_indices),
        ).fetchall()
    return {
        int(row_idx): (modality, source, media_path, text)
        for row_idx, modality, source, media_path, text in rows
    }


def search_multimodal_index(
    pointers: List[Tuple[int, str, str, Optional[str]]],
    mmap_matrix: np.ndarray,
    query_text: str,
    top_k: int = 4,
    modalities: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    if not pointers or mmap_matrix.size == 0:
        return []

    allowed = set(modalities) if modalities else None
    filtered_ptrs = [
        p for p in pointers if allowed is None or p[1] in allowed
    ]
    if not filtered_ptrs:
        return []

    q_vec = embed_texts_in_batches([query_text], batch_size=1)[0]
    row_indices = np.array([p[0] for p in filtered_ptrs], dtype=np.int64)
    scores = mmap_matrix[row_indices] @ q_vec

    k = min(top_k, len(scores))
    top_local = np.argpartition(scores, -k)[-k:]
    top_local = top_local[np.argsort(scores[top_local])[::-1]]

    selected_rows = [int(row_indices[i]) for i in top_local]
    items_map = fetch_items_by_indices(selected_rows)

    hits: List[Dict[str, Any]] = []
    for local_i in top_local:
        r_idx = int(row_indices[local_i])
        if r_idx in items_map:
            modality, source, media_path, text = items_map[r_idx]
            hits.append(
                {
                    "row_idx": r_idx,
                    "modality": modality,
                    "source": source,
                    "media_path": media_path,
                    "score": float(scores[local_i]),
                    "text": text,
                }
            )
    return hits


def format_multimodal_context(hits: List[Dict[str, Any]]) -> str:
    grouped = defaultdict(list)
    for h in hits:
        grouped[(h["modality"], h["source"])].append(h["text"][:1200])

    blocks = []
    for (modality, source), texts in grouped.items():
        joined = "\n...\n".join(texts)
        blocks.append(f"=== MODALITY: {modality} | SOURCE: {source} ===\n{joined}")
    return "\n\n".join(blocks).strip()


def export_multimodal_results(
    session_id: str,
    context_text: str,
    query: str,
    attached_images: List[str],
) -> dict:
    """Exports structured JSON findings to RESULTS_FILE inside DATA_DIR."""
    recent_turns = load_recent_chat_memory(session_id, max_messages=10)
    chat_summary = "\n".join(
        f"{m['role'].upper()}: {m['content'][:1000]}" for m in recent_turns
    )

    prompt = (
        "Summarize the verified multimodal findings into a JSON object with keys:\n"
        '"query", "summary", "modalities_referenced", "source_citations".\n'
        "Ground strictly in the provided Multimodal Evidence and Recent Conversation.\n\n"
        f"Query: {query}\n"
        f"Attached Images: {attached_images}\n\n"
        f"Multimodal Evidence:\n{context_text}\n\n"
        f"Recent Conversation:\n{chat_summary}"
    )

    resp = ollama.chat(
        model=VLM_MODEL,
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
        "attached_images": attached_images,
        "result": parsed,
    }

    existing = load_json_file(RESULTS_FILE, [])
    existing.append(record)
    save_json_file(RESULTS_FILE, existing, indent=2)
    return record


async def run_multimodal_turn(
    pointers: List[Tuple[int, str, str, Optional[str]]],
    mmap_matrix: np.ndarray,
    user_input: str,
    active_context: str,
    session_id: str,
    query_image_path: Optional[str] = None,
    top_k: int = 4,
    max_images_in_context: int = 2,
    max_history_messages: int = 10,
) -> Tuple[str, str, List[str], dict]:
    search_query = user_input
    attached_images: List[str] = []

    if query_image_path:
        q_path = Path(query_image_path).resolve()
        if q_path.exists():
            attached_images.append(str(q_path))
            _, _, _, _, q_caption = await asyncio.to_thread(
                caption_image_sync, str(q_path), "query_image"
            )
            search_query = f"{user_input}\n{q_caption}"

    hits = await asyncio.to_thread(
        search_multimodal_index,
        pointers,
        mmap_matrix,
        search_query,
        top_k,
        None,
    )

    if hits:
        active_context = format_multimodal_context(hits)
        for h in hits:
            mp = h.get("media_path")
            if (
                h["modality"] == "image"
                and mp
                and Path(mp).exists()
                and str(Path(mp).resolve()) not in attached_images
                and len(attached_images) < max_images_in_context
            ):
                attached_images.append(str(Path(mp).resolve()))

    context_to_use = (
        active_context if active_context else "No relevant multimodal evidence found."
    )
    turn_payload = (
        f"Multimodal Evidence Excerpts:\n{context_to_use}\n\nUser Question: {user_input}"
    )

    save_chat_message(session_id, "user", turn_payload)
    db_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + db_turns

    # Attach images to the latest user message for joint text + vision reasoning
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            if attached_images:
                messages[i]["images"] = attached_images
            break

    resp = await asyncio.to_thread(
        lambda: ollama.chat(
            model=VLM_MODEL,
            messages=messages,
            options={"temperature": 0.1},
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
    )
    reply = resp["message"]["content"] or ""
    save_chat_message(session_id, "assistant", reply)

    meta = {
        "hits": len(hits),
        "images_attached": len(attached_images),
        "output_dir": str(DATA_DIR),
    }
    return reply, active_context, attached_images, meta


def main() -> None:
    sample_assets: List[Dict[str, Any]] = [
        {
            "modality": "text",
            "source": "q4_deck.pdf p.12",
            "text": (
                "Rollout v2.4 introduced a new order-lookup query without a composite index on "
                "(tenant_id, created_at), causing full table scans under peak load."
            ),
        },
        {
            "modality": "table",
            "source": "sla.csv",
            "table_text": (
                "Service | Target P99 SLA | Observed Peak P99 | Incident Window\n"
                "orders-api | 200ms | 420ms | 14:05-14:25 UTC"
            ),
        },
        # Uncomment and point to local files when ready:
        # {
        #     "modality": "image",
        #     "source": "latency_p99.png",
        #     "image_path": "./charts/latency_p99.png",
        # },
        # {
        #     "modality": "pdf",
        #     "source": "runbook.pdf",
        #     "pdf_path": "./docs/runbook.pdf",
        # },
    ]

    if not sync_and_index_assets(sample_assets):
        print("No valid multimodal assets indexed.")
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
    last_images: List[str] = []

    print(
        f"\nActive session: {session_id}\n"
        f"Persisted artifacts folder: {DATA_DIR}\n"
        "Commands: '/img <path> <question>' to attach an image | '/export' to save JSON | 'exit'\n"
    )

    while True:
        raw_input_text = input("You: ").strip()
        if not raw_input_text:
            continue
        if raw_input_text.lower() in ("exit", "quit"):
            break

        if raw_input_text.lower() == "/export":
            target_query = last_query or "Current multimodal query"
            exported = export_multimodal_results(
                session_id=session_id,
                context_text=current_context,
                query=target_query,
                attached_images=last_images,
            )
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(exported, indent=2)}\n")
            continue

        query_img: Optional[str] = None
        question = raw_input_text
        if raw_input_text.startswith("/img "):
            parts = raw_input_text[5:].strip().split(maxsplit=1)
            if parts:
                query_img = parts[0].strip('"').strip("'")
                question = parts[1] if len(parts) > 1 else "Analyze this image."

        last_query = question
        reply, current_context, attached_imgs, meta = asyncio.run(
            run_multimodal_turn(
                pointers=index_pointers,
                mmap_matrix=mapped_embeddings,
                user_input=question,
                active_context=current_context,
                session_id=session_id,
                query_image_path=query_img,
            )
        )
        last_images = attached_imgs

        print(
            f"\nAssistant [hits={meta['hits']}, images_attached={meta['images_attached']}]:\n"
            f"{reply}\n"
        )


if __name__ == "__main__":
    main()