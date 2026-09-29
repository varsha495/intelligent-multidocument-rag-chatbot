import os
import shutil
import chromadb

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "docmind"


def get_collection():
    """Always returns a fresh collection from disk."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


def nuke_and_rebuild(keep_files: list[str], upload_dir: str = "./uploads"):
    """
    Wipes chroma_db folder entirely and re-ingests only the kept files.
    Guaranteed to remove deleted file data.
    """
    from ingest import ingest_file

    # Wipe entire chroma_db from disk
    shutil.rmtree(CHROMA_PATH, ignore_errors=True)
    print("🗑️ chroma_db wiped from disk.")

    # Re-ingest remaining files
    for fname in keep_files:
        file_path = os.path.join(upload_dir, fname)
        if os.path.exists(file_path):
            print(f"📄 Re-ingesting: {fname}")
            ingest_file(file_path)
        else:
            print(f"⚠️ File not found, skipping: {fname}")

    print("✅ Rebuild complete.")


# For backward compatibility — ingest.py uses this directly
collection = get_collection()