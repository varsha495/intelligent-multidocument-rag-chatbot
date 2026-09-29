"""
db_cleanup.py — Run this from your project folder to inspect and clean ChromaDB.

Usage:
    python db_cleanup.py              → show all files stored in DB
    python db_cleanup.py delete foo.docx bar.pdf   → delete specific files
    python db_cleanup.py wipe         → delete EVERYTHING from the DB
"""

import sys
import chromadb

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="docmind",
    metadata={"hnsw:space": "cosine"}
)


def show_all():
    results = collection.get()
    ids = results["ids"]
    metadatas = results["metadatas"]

    if not ids:
        print("✅ ChromaDB is empty — no chunks stored.")
        return

    # Group by filename
    files = {}
    for id_, meta in zip(ids, metadatas):
        fname = meta.get("filename", "unknown")
        files.setdefault(fname, []).append(id_)

    print(f"\n📦 ChromaDB contains {len(ids)} total chunks across {len(files)} file(s):\n")
    for fname, fids in files.items():
        print(f"  📄 {fname}  →  {len(fids)} chunks")
        print(f"     ID range: {fids[0]}  ...  {fids[-1]}")
    print()


def delete_files(filenames):
    all_results = collection.get()
    all_ids = all_results["ids"]

    for fname in filenames:
        matching = [id_ for id_ in all_ids if id_.startswith(f"{fname}_")]
        if matching:
            collection.delete(ids=matching)
            print(f"🗑️  Deleted {len(matching)} chunks for '{fname}'")
        else:
            print(f"⚠️  No chunks found for '{fname}' — trying metadata filter...")
            try:
                res = collection.get(where={"filename": fname})
                if res["ids"]:
                    collection.delete(ids=res["ids"])
                    print(f"🗑️  Deleted {len(res['ids'])} chunks via metadata filter for '{fname}'")
                else:
                    print(f"❌  Still not found: '{fname}'")
            except Exception as e:
                print(f"❌  Error: {e}")


def wipe_all():
    results = collection.get()
    ids = results["ids"]
    if not ids:
        print("✅ Already empty.")
        return
    collection.delete(ids=ids)
    print(f"🗑️  Wiped {len(ids)} chunks from ChromaDB.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        show_all()
    elif sys.argv[1] == "wipe":
        confirm = input("⚠️  This will delete ALL data from ChromaDB. Type 'yes' to confirm: ")
        if confirm.strip().lower() == "yes":
            wipe_all()
        else:
            print("Cancelled.")
    elif sys.argv[1] == "delete":
        if len(sys.argv) < 3:
            print("Usage: python db_cleanup.py delete file1.docx file2.pdf")
        else:
            delete_files(sys.argv[2:])
    else:
        print(__doc__)