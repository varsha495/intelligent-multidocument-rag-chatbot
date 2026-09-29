from groq import Groq
from db import get_collection

# ── Clients ──────────────────────────────────────────────────────────────────
groq_client = Groq(api_key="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")

# ── Models ────────────────────────────────────────────────────────────────────
SMALL_MODEL = "llama-3.1-8b-instant"
LARGE_MODEL = "llama-3.3-70b-versatile"

# ── Phrases that indicate a doc-level question ────────────────────────────────
DOC_LEVEL_PHRASES = [
    "what is this", "what's this", "whats this", "what does this",
    "what is the doc", "what is the document", "what is the file",
    "tell me about this", "about this doc", "about this file",
    "summarize", "summary", "overview", "explain this", "describe this",
    "what is it about", "what's it about", "whats it about",
    "hi what", "hey what",
]

def is_doc_level_question(question: str) -> bool:
    q = question.lower().strip()
    return any(phrase in q for phrase in DOC_LEVEL_PHRASES)


# ── STEP 08: Intent Detection ─────────────────────────────────────────────────
def detect_intent(question: str) -> str:
    if is_doc_level_question(question):
        return "summary"

    prompt = f"""Classify this question into exactly ONE of these intents:
- relationship
- causal
- policy
- timeline
- comparative
- summary
- factual

Reply with only the intent label, nothing else.

Question: {question}"""

    response = groq_client.chat.completions.create(
        model=SMALL_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
    )
    intent = response.choices[0].message.content.strip().lower()
    valid = {"relationship", "causal", "policy", "timeline", "comparative", "summary", "factual"}
    return intent if intent in valid else "factual"


# ── STEP 09: Persona-Aware Retrieval ─────────────────────────────────────────
INTENT_TO_PERSONAS = {
    "relationship": ["technical", "finance", "operational", "spreadsheet"],
    "causal":       ["technical", "operational", "finance", "spreadsheet"],
    "policy":       ["policy", "technical"],
    "timeline":     ["operational", "meeting_notes", "technical", "spreadsheet"],
    "comparative":  ["finance", "technical", "policy", "spreadsheet"],
    "summary":      ["technical", "policy", "finance", "meeting_notes", "operational", "spreadsheet"],
    "factual":      ["technical", "finance", "operational", "spreadsheet"],
}


def get_first_chunks(collection, fname: str, n: int = 4) -> list[dict]:
    """Fetch the first N chunks of a file by chunk_index — always intro/abstract content."""
    chunks = []
    for i in range(n):
        chunk_id = f"{fname}_{i}"
        try:
            result = collection.get(ids=[chunk_id])
            if result["documents"]:
                chunks.append({
                    "text": result["documents"][0],
                    "filename": result["metadatas"][0]["filename"],
                    "persona": result["metadatas"][0]["persona"],
                })
        except Exception:
            break
    return chunks


def retrieve_chunks(question: str, intent: str, top_k: int = 8) -> list[dict]:
    collection = get_collection()
    total_docs = collection.count()

    if total_docs == 0:
        return []

    if intent == "summary":
        return _retrieve_per_file(collection, question, chunks_per_file=8)

    safe_k = min(top_k, total_docs)
    priority_personas = INTENT_TO_PERSONAS.get(intent, ["technical"])
    chunks = []

    try:
        results = collection.query(
            query_texts=[question],
            n_results=safe_k,
            where={"persona": {"$in": priority_personas}}
        )
        if results and results["documents"][0]:
            for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                chunks.append({
                    "text": doc,
                    "filename": meta["filename"],
                    "persona": meta["persona"]
                })
    except Exception as e:
        print(f"   ⚠️ Persona-filtered query failed: {e}")

    try:
        fallback = collection.query(query_texts=[question], n_results=safe_k)
        if fallback and fallback["documents"][0]:
            existing_texts = {c["text"] for c in chunks}
            for doc, meta in zip(fallback["documents"][0], fallback["metadatas"][0]):
                if doc not in existing_texts:
                    chunks.append({
                        "text": doc,
                        "filename": meta["filename"],
                        "persona": meta["persona"]
                    })
                    existing_texts.add(doc)
    except Exception as e:
        print(f"   ⚠️ Fallback query failed: {e}")

    return chunks[:top_k]


def _retrieve_per_file(collection, question: str, chunks_per_file: int = 8) -> list[dict]:
    """
    For summary/doc-level questions:
    - Always include the first 4 chunks of each file (abstract, intro)
    - Plus top similarity chunks for the question
    - Deduplicate
    """
    all_results = collection.get()
    filenames = list({meta["filename"] for meta in all_results["metadatas"]})
    print(f"   📂 Summary mode — fetching from {len(filenames)} file(s): {filenames}")

    all_chunks = []
    seen_texts = set()

    for fname in filenames:
        # Always grab first 4 chunks (intro/abstract)
        first_chunks = get_first_chunks(collection, fname, n=4)
        for c in first_chunks:
            if c["text"] not in seen_texts:
                all_chunks.append(c)
                seen_texts.add(c["text"])

        # Then get top similarity chunks
        total_in_file = sum(1 for m in all_results["metadatas"] if m["filename"] == fname)
        safe_k = min(chunks_per_file, total_in_file)
        if safe_k == 0:
            continue
        try:
            results = collection.query(
                query_texts=[question],
                n_results=safe_k,
                where={"filename": fname}
            )
            if results and results["documents"][0]:
                for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                    if doc not in seen_texts:
                        all_chunks.append({
                            "text": doc,
                            "filename": meta["filename"],
                            "persona": meta["persona"]
                        })
                        seen_texts.add(doc)
        except Exception as e:
            print(f"   ⚠️ Could not retrieve chunks for '{fname}': {e}")

    return all_chunks


# ── STEP 10: Conflict Detection ───────────────────────────────────────────────
def detect_conflict(chunks: list[dict], question: str) -> tuple[bool, str]:
    if len(chunks) < 2:
        return False, ""

    sample_chunks = chunks[:3]
    chunks_text = "\n\n".join([
        f"[{c['filename']}]: {c['text'][:300]}" for c in sample_chunks
    ])

    prompt = f"""Do these document chunks contradict each other for this question?

Question: {question}

Chunks:
{chunks_text}

Reply with ONLY one of:
CONFLICT
<one sentence reason>

NO_CONFLICT
<one sentence reason>"""

    response = groq_client.chat.completions.create(
        model=SMALL_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50,
    )
    result = response.choices[0].message.content.strip()
    has_conflict = result.startswith("CONFLICT")
    explanation = result.split("\n", 1)[1].strip() if "\n" in result else ""
    return has_conflict, explanation


# ── MAIN: Full Retrieve Pipeline ──────────────────────────────────────────────
def retrieve(question: str) -> dict:
    print(f"\n🔍 Question: {question}")

    intent = detect_intent(question)
    print(f"   Intent detected: {intent}")

    chunks = retrieve_chunks(question, intent)
    print(f"   Chunks retrieved: {len(chunks)}")
    for fname in set(c["filename"] for c in chunks):
        count = sum(1 for c in chunks if c["filename"] == fname)
        print(f"      • {fname}: {count} chunks")

    has_conflict, conflict_explanation = detect_conflict(chunks, question)
    if has_conflict:
        print(f"   ⚠️ Conflict detected: {conflict_explanation}")

    return {
        "question": question,
        "intent": intent,
        "chunks": chunks,
        "has_conflict": has_conflict,
        "conflict_explanation": conflict_explanation,
    }


# ── Run directly for testing ──────────────────────────────────────────────────
if __name__ == "__main__":
    question = input("Ask a question: ")
    result = retrieve(question)

    print("\n── Retrieved Chunks ──")
    for i, chunk in enumerate(result["chunks"]):
        print(f"\n[{i+1}] From: {chunk['filename']} (persona: {chunk['persona']})")
        print(chunk["text"][:300])

    if result["has_conflict"]:
        print(f"\n⚠️ CONFLICT DETECTED: {result['conflict_explanation']}")