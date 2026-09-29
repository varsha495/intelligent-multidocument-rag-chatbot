import os
import re
import fitz  # PyMuPDF
import pdfplumber
import requests
from docx import Document
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from db import get_collection

# ── Clients ──────────────────────────────────────────────────────────────────
groq_client = Groq(api_key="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")

SMALL_MODEL = "llama-3.1-8b-instant"


# ── STEP 02: Extract Text ─────────────────────────────────────────────────────
def extract_text(file_path: str) -> str:
    ext = file_path.split(".")[-1].lower()

    if ext == "txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext in ["docx", "doc"]:
        doc = Document(file_path)
        text = ""

        # Extract paragraph text
        for para in doc.paragraphs:
            if para.text.strip():
                text += para.text + "\n"

            # Extract hyperlink URLs from paragraph XML relationships
            for rel in doc.part.rels.values():
                if "hyperlink" in rel.reltype:
                    url = rel._target
                    if url and url.startswith("http"):
                        text += f" {url}\n"

        # Extract table content
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    text += " — ".join(cells) + "\n\n"

        return text

    elif ext == "pdf":
        text = ""
        with fitz.open(file_path) as pdf:
            for page in pdf:
                text += page.get_text()
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                table = page.extract_table()
                if table:
                    for row in table:
                        cleaned = [cell.replace("\n", " ") if cell else "" for cell in row]
                        text += " | ".join(cleaned) + "\n"
        return text

    elif ext in ["xlsx", "xls"]:
        import pandas as pd
        df = pd.read_excel(file_path, nrows=500)
        df = df.dropna(axis=1, how="all")
        return df.to_string(index=False)

    elif ext == "csv":
        import pandas as pd
        df = pd.read_csv(file_path, nrows=500)
        df = df.dropna(axis=1, how="all")
        return df.to_string(index=False)

    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ── AUTO-FETCH: Download and ingest linked Excel/CSV from URLs ────────────────
def download_and_ingest(url: str, uploads_dir: str = "./uploads"):
    try:
        print(f"   🔗 Found linked file: {url}")
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        fname = url.split("/")[-1].split("?")[0]
        if not fname:
            fname = "linked_file.xlsx"

        save_path = os.path.join(uploads_dir, fname)
        os.makedirs(uploads_dir, exist_ok=True)

        with open(save_path, "wb") as f:
            f.write(response.content)

        print(f"   ✅ Downloaded: {fname}")
        ingest_file(save_path)

    except requests.exceptions.RequestException as e:
        print(f"   ⚠️ Could not fetch {url}: {e}")
    except Exception as e:
        print(f"   ⚠️ Failed to ingest linked file from {url}: {e}")


# ── STEP 03: Normalize Text ───────────────────────────────────────────────────
def normalize_text(text: str) -> str:
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(Page\s+\d+\s+(of\s+\d+)?|-\s*\d+\s*-)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[•∙◦▪▸\t\x0c\xa0]", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── STEP 04: Detect Persona ───────────────────────────────────────────────────
def detect_persona(text: str) -> str:
    prompt = f"""You are a document classifier. Read the beginning of this document and classify it into exactly ONE of these personas:
- technical
- policy
- finance
- meeting_notes
- operational
- spreadsheet

Reply with only the persona label, nothing else.

Document (first 1000 chars):
{text[:1000]}"""

    response = groq_client.chat.completions.create(
        model=SMALL_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
    )
    persona = response.choices[0].message.content.strip().lower()
    valid = {"technical", "policy", "finance", "meeting_notes", "operational", "spreadsheet"}
    return persona if persona in valid else "technical"


# ── STEP 05: Adaptive Chunking ────────────────────────────────────────────────
MIN_CHUNKS = 10

def chunk_text(text: str, persona: str) -> list[str]:

    if persona == "technical":
        sections = re.split(
            r"\n(?="
            r"Abstract|Introduction|Background|Related Work|Methodology|Methods|"
            r"Experiments?|Results?|Discussion|Conclusion|References|Appendix|"
            r"[A-Z][A-Z\s]{3,}:?\n|#{1,3} "
            r")",
            text,
            flags=re.IGNORECASE
        )
        chunks = [s.strip() for s in sections if len(s.strip()) > 50]
        if len(chunks) < MIN_CHUNKS:
            chunks = _default_split(text, chunk_size=500, overlap=100)

    elif persona == "policy":
        sections = re.split(r"\n(?=\d+[\.\d]*\s|Section\s+\d+)", text, flags=re.IGNORECASE)
        chunks = [s.strip() for s in sections if len(s.strip()) > 80]
        if len(chunks) < MIN_CHUNKS:
            chunks = _default_split(text, chunk_size=500, overlap=60)

    elif persona == "meeting_notes":
        sections = re.split(r"\n(?=[A-Z][a-z]+\s?[A-Z]?[a-z]*:\s)", text)
        chunks = [s.strip() for s in sections if len(s.strip()) > 50]
        if len(chunks) < MIN_CHUNKS:
            chunks = _default_split(text, chunk_size=400, overlap=50)

    elif persona in ["finance", "spreadsheet"]:
        chunks = _default_split(text, chunk_size=300, overlap=30)

    else:
        chunks = _default_split(text, chunk_size=500, overlap=60)

    if not chunks:
        chunks = _default_split(text, chunk_size=400, overlap=80)

    return chunks


def _default_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


# ── STEP 06: Store in ChromaDB ────────────────────────────────────────────────
def embed_and_store(chunks: list[str], filename: str, persona: str):
    if not chunks:
        raise ValueError(f"No chunks to store for '{filename}'.")

    collection = get_collection()
    ids = [f"{filename}_{i}" for i in range(len(chunks))]
    metadatas = [{"filename": filename, "persona": persona, "chunk_index": i} for i in range(len(chunks))]

    collection.add(documents=chunks, ids=ids, metadatas=metadatas)
    print(f"✅ Stored {len(chunks)} chunks from '{filename}' (persona: {persona})")


# ── MAIN: Full Ingest Pipeline ────────────────────────────────────────────────
def ingest_file(file_path: str):
    filename = os.path.basename(file_path)
    ext = filename.split(".")[-1].lower()
    print(f"\n📄 Ingesting: {filename}")

    raw_text = extract_text(file_path)
    clean_text = normalize_text(raw_text)

    if not clean_text.strip():
        raise ValueError(f"No text could be extracted from '{filename}'.")

    # Force spreadsheet persona for Excel/CSV
    if ext in ["xlsx", "xls", "csv"]:
        persona = "spreadsheet"
    else:
        persona = detect_persona(clean_text)

        # Auto-fetch any direct Excel/CSV links found in PDFs or DOCX files
        if ext in ["pdf", "docx", "doc"]:
            urls = re.findall(r'https?://\S+', clean_text)
            for url in urls:
                url = url.rstrip(".,;)")
                if any(url.endswith(e) for e in [".xlsx", ".xls", ".csv"]):
                    download_and_ingest(url)

    print(f"   Persona detected: {persona}")

    chunks = chunk_text(clean_text, persona)
    print(f"   Chunks created: {len(chunks)}")

    embed_and_store(chunks, filename, persona)


# ── Run directly for testing ──────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        ingest_file(sys.argv[1])
    else:
        print("Usage: python ingest.py <path_to_file>")