from groq import Groq
from retrieve import retrieve

# ── Clients ──────────────────────────────────────────────────────────────────
groq_client = Groq(api_key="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")


# ── STEP 11: Generate Final Answer ───────────────────────────────────────────
def generate_answer(retrieve_result: dict) -> str:
    question = retrieve_result["question"]
    chunks = retrieve_result["chunks"]
    has_conflict = retrieve_result["has_conflict"]
    conflict_explanation = retrieve_result["conflict_explanation"]

    # Group chunks by file so every file gets represented
    chunks_by_file = {}
    for c in chunks:
        fname = c["filename"]
        if fname not in chunks_by_file:
            chunks_by_file[fname] = []
        chunks_by_file[fname].append(c)

    # Take up to 3 chunks per file so no file gets crowded out
    selected_chunks = []
    for fname, file_chunks in chunks_by_file.items():
        selected_chunks.extend(file_chunks[:3])

    context = "\n\n".join([
        f"[Source: {c['filename']}]\n{c['text'][:400]}"
        for c in selected_chunks
    ])

    prompt = f"""You are a helpful assistant answering questions based on uploaded documents.

Using the documents below, answer the question as completely and confidently as possible.
Compile all relevant information across documents into one well-structured, detailed response.
Always mention which file the information came from.
- If multiple files are uploaded, cover ALL of them in your answer
- Give a clear, detailed answer — not too technical, not too vague
- If the answer contains tabular data, columns, or rows, ALWAYS format it as a markdown table
Never say you "could not find" information if it is present anywhere in the chunks.
Never contradict yourself — if you already described the topic, do not then say you could not find it.
Be confident and direct. Do not hedge unnecessarily.

Documents:
{context}

Question: {question}

Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800,
    )

    answer = response.choices[0].message.content.strip()

    if has_conflict:
        answer += f"\n\n⚠️ Conflict detected across sources: {conflict_explanation}"

    return answer


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    question = input("Ask a question: ")
    result = retrieve(question)
    answer = generate_answer(result)

    print("\n── Answer ──")
    print(answer)

    print("\n── Sources ──")
    seen = set()
    for chunk in result["chunks"]:
        if chunk["filename"] not in seen:
            print(f"  📄 {chunk['filename']} (persona: {chunk['persona']})")
            seen.add(chunk["filename"])