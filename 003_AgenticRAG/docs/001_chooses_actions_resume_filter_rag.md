# Agentic RAG Resume Screening Pipeline (`002_agentic_rag_resumes.py`)

An autonomous, multi-step **Agentic Retrieval-Augmented Generation (RAG)** system for indexing, searching, inspecting, and shortlisting PDF candidate resumes locally using **Ollama** (`nomic-embed-text` + `llama3.2`), **SQLite** (for both chunk storage and persistent multi-turn conversation memory), and **memory-mapped NumPy** arrays.

---

## 1. Architecture & Data Flow

```text
[ Resume PDFs ] ---> (pypdf) ---> [ 1000-char Chunks (150 overlap) ]
                                            |
                                            v
                              [ ollama.embed(nomic-embed-text) ]
                                            |
                                            v
                             [ L2-Normalized Vectors (float32) ]
                                            |
                    +-----------------------+-----------------------+
                    v                                               v
        [ SQLite: chunks.db ]                        [ NumPy: embeddings.npy ]
         - chunks(row_idx, filename, text)            (mmap_mode="r" matrix)
         - chat_memory(id, session_id, role, ...)           |
                    ^                                       |
                    | (Tool Reads & Memory Queries)         | (Cosine dot product)
                    +-------------------+-------------------+
                                        |
                                        v
                   +-----------------------------------------+
                   |   Agentic Reasoning Loop (Max 4 Steps)  |
                   |   ollama.chat(llama3.2, format="json")  |
                   +-----------------------------------------+
                     |             |             |          |
      +--------------+             |             |          +--------------+
      v                            v             v                         v
[search_resumes]       [inspect_candidate] [export_shortlist]       [final_answer]
(Semantic top-K)       (Full SQLite file)  (JSON shortlist)     (Grounded reply + DB save)
```

---

## 2. How Agentic RAG Differs from Simple RAG

* **Autonomous Action Planning (`run_agent_turn`)**: Instead of a fixed single-pass retrieve-and-answer flow, `llama3.2` operates in a multi-step reasoning loop (up to `MAX_AGENT_STEPS = 4`), choosing the next JSON action based on the user's request, SQLite conversation memory, and its step-by-step scratchpad.
* **Iterative Query Refinement (`search_resumes`)**: If initial vector matches are incomplete or need a narrower focus, the agent rewrites the search query and runs another semantic search before answering.
* **Deep Profile Inspection (`inspect_candidate_file`)**: When a candidate excerpt looks promising but lacks full context, the agent fetches all indexed chunks for that specific `.pdf` directly from SQLite.
* **Persistent SQLite Chat Memory (`chat_memory` table)**: Stores user and assistant turns across sessions inside `chunks.db`, allowing you to resume previous `session_id` threads on startup.
* **Grounded Shortlist Export (`export_shortlist`)**: Can be triggered autonomously by the agent or manually via `/export` to write validated candidate JSON evaluations to `shortlisted_results.json`.

---

## 3. Prerequisites & Installation

### 3.1 System & Ollama Setup
1. **Python 3.9+** (`sqlite3` is included in the standard library).
2. **Ollama** installed and running locally ([ollama.com](https://ollama.com)).
3. Pull the required embedding and chat models:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

### 3.2 Python Dependencies
Install the third-party libraries via `pip`:
```bash
pip install numpy ollama pypdf
```

---

## 4. Storage Layout & Database Schemas

All generated files are stored relative to the executing script path (`outputs/<script_stem>/`):

### 4.1 SQLite Database (`outputs/<script_stem>/chunks.db`)
1. **`chunks` table** (stores extracted text aligned 1-to-1 with `embeddings.npy`):
   ```sql
   CREATE TABLE IF NOT EXISTS chunks (
       row_idx INTEGER PRIMARY KEY,
       filename TEXT NOT NULL,
       text TEXT NOT NULL
   );
   CREATE INDEX IF NOT EXISTS idx_chunks_filename ON chunks(filename);
   ```
2. **`chat_memory` table** (stores multi-turn conversation history across sessions):
   ```sql
   CREATE TABLE IF NOT EXISTS chat_memory (
       id INTEGER PRIMARY KEY AUTOINCREMENT,
       session_id TEXT NOT NULL,
       role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
       content TEXT NOT NULL,
       timestamp TEXT NOT NULL
   );
   CREATE INDEX IF NOT EXISTS idx_chat_memory_session ON chat_memory(session_id, id);
   ```

### 4.2 Vector Matrix & Export Artifacts
* **`embeddings.npy`**: 2D `np.float32` matrix of L2-normalized chunk embeddings loaded via `mmap_mode="r"`.
* **`shortlisted_results.json`**: Persistent JSON log of timestamped shortlist evaluations (`filename`, `role_fit`, `matching_skills`, `experience_summary`).

---

## 5. Complete Source Code (`002_agentic_rag_resumes.py`)

```python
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

MAX_AGENT_STEPS = 4

AGENT_SYSTEM_PROMPT = """You are an Agentic RAG technical recruiter assistant screening candidate resumes.
You have access to actions that you can invoke by returning ONLY a valid JSON object (no markdown fences):

1. Search resumes semantically:
   {"action": "search_resumes", "query": "<refined skill or role query>", "top_chunks": 12, "top_candidates": 4, "reason": "<why searching>"}

2. Read all indexed chunks for a specific resume filename:
   {"action": "inspect_candidate_file", "filename": "<exact_filename.pdf>", "reason": "<why inspecting full file>"}

3. Export a structured JSON shortlist to disk:
   {"action": "export_shortlist", "skill_requirement": "<role or skills>", "reason": "<why exporting>"}

4. Provide the final grounded answer to the user:
   {"action": "final_answer", "answer": "<clear, factual response grounded strictly in retrieved evidence and chat memory>"}

Rules:
- Ground every claim strictly in retrieved resume chunks and conversation history. Never invent skills, years, or employers.
- If the first search does not return relevant matches or you need a more specific angle, perform another search_resumes with a refined query before final_answer.
- If a candidate looks promising but details are cut off, call inspect_candidate_file on that filename.
- Only call export_shortlist when the user asks to export/save a shortlist or when sufficient candidates have been evaluated.
- Always finish with {"action": "final_answer", ...} once you have enough evidence.
"""


def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(conn):
    """Creates chunks and chat_memory tables if they do not already exist."""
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
            f"SELECT row_idx, text FROM chunks WHERE row_idx IN ({placeholders})",
            tuple(unique_indices),
        ).fetchall()
    return {row_idx: text for row_idx, text in rows}


def tool_search_resumes(pointers, mmap_matrix, query: str, top_chunks=12, top_candidates=4) -> dict:
    if not pointers or mmap_matrix.size == 0:
        return {}

    query_vec = np.asarray(
        ollama.embed(model=EMBED_MODEL, input=query)["embeddings"][0],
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


def tool_inspect_candidate_file(filename: str, max_chars: int = 5000) -> str:
    """Retrieves all indexed chunks for a specific resume filename from SQLite."""
    if not DB_FILE.is_file():
        return "Database not found."
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            "SELECT text FROM chunks WHERE filename = ? ORDER BY row_idx ASC",
            (filename,),
        ).fetchall()
    if not rows:
        return f"No chunks found for filename: {filename}"
    full_resume_text = "\n---\n".join(r[0] for r in rows)
    return full_resume_text[:max_chars]


def tool_export_shortlist(session_id: str, evidence_context: str, skill_requirement: str) -> list:
    """Evaluates evidence via LLM and appends a structured JSON shortlist to RESULTS_FILE."""
    prompt = (
        "You are a technical recruiter screening candidate resumes.\n"
        "Evaluate the resume evidence below against the Required Skill Set.\n"
        "Return ONLY a valid JSON array of objects with keys: "
        '"filename", "role_fit", "matching_skills", "experience_summary".\n'
        "Rules:\n"
        "1. Only include candidates who genuinely match the required skills/role.\n"
        "2. Do NOT invent skills or facts not present in the evidence.\n"
        "3. Return [] if no candidates match.\n\n"
        f"Required Skill Set: {skill_requirement}\n\n"
        f"Evidence:\n{evidence_context}"
    )
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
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


def parse_agent_decision(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict) and "action" in data:
            return data
    except json.JSONDecodeError:
        pass
    return {"action": "final_answer", "answer": raw_text.strip()}


def run_agent_turn(
    pointers,
    mmap_matrix,
    user_input: str,
    session_id: str,
    max_history_messages: int = 10,
):
    """Runs a multi-step Agentic RAG loop with SQLite chat memory and tool actions."""
    save_chat_message(session_id, "user", user_input)
    past_turns = load_recent_chat_memory(session_id, max_messages=max_history_messages)

    scratchpad_lines = []
    collected_evidence = ""
    final_answer_text = ""

    for step in range(1, MAX_AGENT_STEPS + 1):
        scratchpad_text = "\n".join(scratchpad_lines) if scratchpad_lines else "None yet."
        agent_prompt = (
            f"Conversation Memory:\n{json.dumps(past_turns, ensure_ascii=False)}\n\n"
            f"Agent Scratchpad (Step {step}/{MAX_AGENT_STEPS}):\n{scratchpad_text}\n\n"
            f"Current User Request: {user_input}\n\n"
            "Choose your next JSON action."
        )

        response = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": agent_prompt},
            ],
            format="json",
        )

        decision = parse_agent_decision(response["message"]["content"])
        action = decision.get("action")

        if action == "search_resumes":
            query = decision.get("query") or user_input
            top_chunks = int(decision.get("top_chunks", 12))
            top_candidates = int(decision.get("top_candidates", 4))
            reason = decision.get("reason", "")
            print(f"  [Agent Step {step}] search_resumes(query={query!r}) — {reason}")

            matches = tool_search_resumes(pointers, mmap_matrix, query, top_chunks, top_candidates)
            formatted = "".join(
                f"=== FILE: {fname} (score={info['score']}) ===\n{info['excerpts']}\n\n"
                for fname, info in matches.items()
            ) or "No chunks matched."
            collected_evidence += f"\n[Search Query: {query}]\n{formatted}"
            scratchpad_lines.append(f"Step {step} search_resumes({query!r}) -> {formatted[:2500]}")

        elif action == "inspect_candidate_file":
            filename = decision.get("filename", "")
            reason = decision.get("reason", "")
            print(f"  [Agent Step {step}] inspect_candidate_file(filename={filename!r}) — {reason}")

            content = tool_inspect_candidate_file(filename)
            collected_evidence += f"\n[Full File Inspection: {filename}]\n{content}\n"
            scratchpad_lines.append(f"Step {step} inspect_candidate_file({filename!r}) -> {content[:2500]}")

        elif action == "export_shortlist":
            req_skills = decision.get("skill_requirement") or user_input
            reason = decision.get("reason", "")
            print(f"  [Agent Step {step}] export_shortlist(skills={req_skills!r}) — {reason}")

            shortlisted = tool_export_shortlist(session_id, collected_evidence or scratchpad_text, req_skills)
            scratchpad_lines.append(
                f"Step {step} export_shortlist -> exported {len(shortlisted)} candidate(s) to {RESULTS_FILE.name}."
            )

        else:
            final_answer_text = decision.get("answer") or response["message"]["content"]
            break

    if not final_answer_text:
        synthesis_prompt = (
            f"Based strictly on the evidence below and conversation history, answer: {user_input}\n\n"
            f"Evidence:\n{collected_evidence or scratchpad_text}"
        )
        synth_resp = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": "Answer accurately using only provided evidence. Do not invent facts."},
                {"role": "user", "content": synthesis_prompt},
            ],
        )
        final_answer_text = synth_resp["message"]["content"]

    save_chat_message(session_id, "assistant", final_answer_text)
    return final_answer_text, collected_evidence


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

    last_evidence = ""
    last_topic = ""

    print(
        f"\nActive session: {session_id}\n"
        "Commands: '/export' to save JSON shortlist now | 'exit'\n"
    )

    while True:
        raw_input_text = input("You: ").strip()
        if not raw_input_text:
            continue
        if raw_input_text.lower() in ("exit", "quit"):
            break

        if raw_input_text.lower() == "/export":
            target_skills = last_topic or "Current discussed role and skills"
            shortlist = tool_export_shortlist(session_id, last_evidence, target_skills)
            print(f"\nExported to {RESULTS_FILE}:\n{json.dumps(shortlist, indent=2)}\n")
            continue

        last_topic = raw_input_text
        reply, last_evidence = run_agent_turn(
            pointers=index_pointers,
            mmap_matrix=mapped_embeddings,
            user_input=raw_input_text,
            session_id=session_id,
        )
        print(f"\nAssistant:\n{reply}\n")
```

---

## 6. Execution Walkthrough

1. **Start the Agentic RAG pipeline**:
   ```bash
   python 002_agentic_rag_resumes.py
   ```
2. **Select the resume folder & session**:
   ```text
   Enter folder path containing resume PDFs: ./resumes
   Found 3 new resume(s) to index: alice.pdf, bob.pdf, charlie.pdf
   Sync complete! Total chunks in store: 21

   Memory-mapped 21 vectors (shape: (21, 768)).

   Active session: 20261211_192200
   Commands: '/export' to save JSON shortlist now | 'exit'
   ```
3. **Run multi-step agent queries**:
   * `You: Find senior backend engineers with Python and distributed systems experience, inspect the strongest candidate's full resume, and summarize their impact.`
   * The agent autonomously runs `search_resumes`, follows up with `inspect_candidate_file`, logs the exchange to SQLite `chat_memory`, and returns `final_answer`.
   * Type `/export` at any time (or ask the agent to export the shortlist) to save the structured JSON shortlist to `outputs/002_agentic_rag_resumes/shortlisted_results.json`.