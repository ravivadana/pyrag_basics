# Self-RAG Resume Screening Pipeline (`004_self_rag_resumes.py`)

A locally-hosted **Self-Reflective Retrieval-Augmented Generation (Self-RAG)** resume screening pipeline powered by **Ollama** (`nomic-embed-text` + `llama3.2`), **SQLite3** (`chunks` + `chat_memory`), and **memory-mapped NumPy** (`embeddings.npy`).

---

## 1. How Self-RAG Improves Over Previous RAG Architectures

| Architecture | Retrieval Strategy | Quality Control / Verification | Key Advantage |
| :--- | :--- | :--- | :--- |
| **Simple RAG** | Fixed top-K vector search on every query | None (blindly trusts top-K chunks) | Fast baseline |
| **RAG + Memory** | Fixed top-K search + SQLite session history | None | Multi-turn context |
| **Agentic RAG** | Multi-step autonomous tool loop | Planner decides next tool call | Dynamic multi-step lookup |
| **Graph RAG** | Vector search + SQLite entity/edge triples | Relational neighborhood expansion | Multi-hop entity links |
| **Self-RAG (`004`)** | **Adaptive routing + relevance grading (`ISREL`) + critique loop (`ISSUP` / `ISUSE`)** | **3-stage self-reflection & auto-revision** | **Filters irrelevant chunks & catches unsupported claims before replying** |

### Core Self-Reflection Gates in `004_self_rag_resumes.py`

1. **Retrieval Routing & Query Refinement (`decide_retrieval_and_query`):**
   - Evaluates whether new retrieval is actually required (`retrieve: true/false`) based on `has_active_context` and rewrites the recruiter query into concise skill/role search terms.
2. **Chunk Relevance Grading (`grade_chunks_relevance` — `ISREL`):**
   - Grades each vector-retrieved resume chunk (`relevant: true/false`) using `llama3.2` (`format="json"`), discarding noisy or tangential chunks before drafting an answer.
3. **Support & Utility Critique Loop (`critique_answer` — `ISSUP` & `ISUSE`):**
   - Evaluates the generated draft against the verified resume excerpts for factual grounding (`SUPPORTED` | `PARTIAL` | `UNSUPPORTED`) and recruiter usefulness (`USEFUL` | `NOT_USEFUL`).
   - If the draft is `UNSUPPORTED` or `NOT_USEFUL`, automatically runs a targeted revision pass (`MAX_SELF_RAG_RETRIES = 1`) using the critic's feedback.

---

## 2. Prerequisites & Setup

- **Python 3.9+** (`sqlite3` is included in the Python standard library)
- **Ollama** running locally with both models pulled:
  ```bash
  ollama pull nomic-embed-text
  ollama pull llama3.2
  ```
- **Required Python packages:**
  ```bash
  pip install numpy ollama pypdf
  ```

---

## 3. Storage & Output Layout (`outputs/<script_stem>/`)

Running `004_self_rag_resumes.py` creates `outputs/004_self_rag_resumes/` containing:

- **`chunks.db` (SQLite3):**
  - `chunks`: `row_idx` (INTEGER PK), `filename` (INDEXED), `text`
  - `chat_memory`: `id` (PK AUTOINCREMENT), `session_id` (INDEXED), `role` (`'user'` | `'assistant'`), `content`, `timestamp`
- **`embeddings.npy`:** 2D L2-normalized `float32` vector matrix memory-mapped via `np.load(..., mmap_mode="r")`.
- **`shortlisted_results.json`:** Appended JSON records containing `timestamp`, `session_id`, `required_skills`, and `shortlisted_candidates`.

---

## 4. Running the Pipeline

```bash
python 004_self_rag_resumes.py
```

1. Enter the directory path containing candidate `.pdf` resumes.
2. `sync_and_index_folder()` incrementally indexes new PDFs in batches (`EMBED_BATCH_SIZE = 24`, `OLLAMA_KEEP_ALIVE = "10m"`) and purges deleted PDFs while compacting `row_idx`.
3. Resume a recent SQLite `session_id` or press **Enter** to start a new session.
4. Interactive commands:
   - Enter any recruiter question (e.g., *"Who has Python and FastAPI experience?"* followed by *"Compare the top two"*).
   - Type `/export` to export a verified JSON shortlist to `shortlisted_results.json`.
   - Type `exit` or `quit` to exit.