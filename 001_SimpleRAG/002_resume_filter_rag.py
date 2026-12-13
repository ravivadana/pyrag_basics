import math
import os
from collections import defaultdict
import ollama
from pypdf import PdfReader

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"

# In-memory store: [(filename, chunk_text, embedding_vector), ...]
VECTOR_STORE = []


def load_resumes_from_folder(folder_path, chunk_size=1000, overlap=150):
    """Reads all PDF resumes in a folder and splits them while preserving filename metadata."""
    chunks_with_meta = []
    pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".pdf")]

    if not pdf_files:
        return []

    print(f"Found {len(pdf_files)} PDF resumes. Extracting text...")
    for filename in pdf_files:
        filepath = os.path.join(folder_path, filename)
        reader = PdfReader(filepath)
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

        start = 0
        while start < len(full_text):
            end = start + chunk_size
            chunk = full_text[start:end].strip()
            if chunk:
                chunks_with_meta.append((filename, chunk))
            start += chunk_size - overlap

    return chunks_with_meta


def index_resumes(chunks_with_meta):
    """Embeds all resume chunks and keeps them in RAM."""
    print(f"Indexing {len(chunks_with_meta)} resume sections into memory...")
    for filename, chunk in chunks_with_meta:
        res = ollama.embed(model=EMBED_MODEL, input=chunk)
        VECTOR_STORE.append((filename, chunk, res["embeddings"][0]))
    print("All profiles indexed and ready!\n")


def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    return dot / (norm1 * norm2)


def retrieve_top_candidates(skill_query, top_chunks=12, top_candidates=4):
    """Finds top matching chunks and groups them by candidate PDF filename."""
    query_vec = ollama.embed(model=EMBED_MODEL, input=skill_query)["embeddings"][0]

    scored = [
        (cosine_similarity(query_vec, vec), filename, text)
        for filename, text, vec in VECTOR_STORE
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    # Group matched excerpts by candidate file
    candidate_profiles = defaultdict(list)
    candidate_best_score = {}

    for score, filename, text in scored[:top_chunks]:
        candidate_profiles[filename].append(text)
        if filename not in candidate_best_score:
            candidate_best_score[filename] = score

    # Rank candidates by their strongest matching section
    ranked_files = sorted(
        candidate_profiles.keys(),
        key=lambda f: candidate_best_score[f],
        reverse=True,
    )[:top_candidates]

    return {f: "\n...\n".join(candidate_profiles[f]) for f in ranked_files}


def filter_profiles(skill_requirement):
    """Retrieves top matching profiles and asks the local LLM to evaluate & filter them."""
    matched_candidates = retrieve_top_candidates(skill_requirement)

    if not matched_candidates:
        return "No matching profiles found."

    formatted_context = ""
    for filename, excerpts in matched_candidates.items():
        formatted_context += f"=== PROFILE FILE: {filename} ===\n{excerpts}\n\n"

    prompt = (
        "You are a technical recruiter screening candidate resumes.\n"
        "Evaluate the candidate profiles below against the Required Skill Set.\n"
        "Rules:\n"
        "1. Only include candidates who actually match the required role/skills.\n"
        "2. For each matching candidate, list: File Name, Role Fit, Matching Skills Found, and Years/Level of Experience (if mentioned).\n"
        "3. Do NOT invent skills that are not written in the profile excerpts.\n\n"
        f"Required Skill Set: {skill_requirement}\n\n"
        f"Candidate Profiles:\n{formatted_context}"
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


if __name__ == "__main__":
    # 1. Ask for the folder path containing all resumes
    while True:
        folder = input("Enter folder path containing resume PDFs: ").strip().strip('"').strip("'")
        if os.path.isdir(folder):
            break
        print("Invalid folder path. Please try again.\n")

    # 2. Load and index all resumes in memory
    resume_chunks = load_resumes_from_folder(folder)
    if not resume_chunks:
        print("No PDF files found in that folder.")
        exit()
    index_resumes(resume_chunks)

    # 3. Filter candidates interactively
    while True:
        skills = input("Enter required skills/role to filter (or 'exit'): ").strip()
        if skills.lower() in ("exit", "quit"):
            break
        if skills:
            print("\n--- Matching Candidates ---\n")
            print(filter_profiles(skills))
            print("\n---------------------------\n")
