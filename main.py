import os
import shutil
import chromadb
import streamlit as st
from ingest import ingest_file
from retrieve import retrieve
from generate import generate_answer

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="DocMind", page_icon="🧠", layout="wide")

st.title("🧠 DocMind")
st.caption("Upload your documents and ask anything across all of them.")

# ── Fresh collection helper ───────────────────────────────────────────────────
def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection(
        name="docmind",
        metadata={"hnsw:space": "cosine"}
    )

# ── Session State ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []
if "deleted_files" not in st.session_state:
    st.session_state.deleted_files = set()

# ── Sidebar: File Upload ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, Excel or CSV files",
        type=["pdf", "docx", "txt", "xlsx", "xls", "csv"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            if (uploaded_file.name not in st.session_state.ingested_files and
                    uploaded_file.name not in st.session_state.deleted_files):

                temp_path = os.path.join("uploads", uploaded_file.name)
                os.makedirs("uploads", exist_ok=True)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        ingest_file(temp_path)
                        st.session_state.ingested_files.append(uploaded_file.name)
                        st.success(f"✅ {uploaded_file.name} ready")
                    except Exception as e:
                        st.error(f"❌ Failed: {uploaded_file.name} — {str(e)}")

    # Show ingested files with delete button
    if st.session_state.ingested_files:
        st.divider()
        st.subheader("📄 Loaded Documents")

        # Clear All button
        if st.button("🗑️ Clear All Documents"):
            try:
                client = chromadb.PersistentClient(path="./chroma_db")
                client.delete_collection("docmind")
                if os.path.exists("uploads"):
                    shutil.rmtree("uploads")
                    os.makedirs("uploads")
                st.session_state.ingested_files = []
                st.session_state.deleted_files = set()
                st.session_state.chat_history = []
                st.toast("✅ All documents cleared!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")

        # Individual file list with delete button
        for fname in st.session_state.ingested_files.copy():
            file_col, btn_col = st.columns([3, 1])
            with file_col:
                st.write(f"• {fname}")
            with btn_col:
                if st.button("🗑️", key=f"delete_{fname}"):
                    try:
                        collection = get_collection()
                        res = collection.get(where={"filename": fname})
                        if res["ids"]:
                            collection.delete(ids=res["ids"])
                        st.session_state.ingested_files.remove(fname)
                        st.session_state.deleted_files.add(fname)
                        upload_path = os.path.join("uploads", fname)
                        if os.path.exists(upload_path):
                            os.remove(upload_path)
                        st.toast(f"✅ {fname} removed")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error removing: {str(e)}")

# ── Main: Chat Interface ──────────────────────────────────────────────────────
if not st.session_state.ingested_files:
    st.info("👈 Upload at least one document from the sidebar to get started.")
else:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about your documents...")

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = retrieve(question)
                    answer = generate_answer(result)

                    st.markdown(answer)

                    with st.expander("🔍 Details"):
                        st.write(f"**Intent detected:** {result['intent']}")
                        st.write("**Sources used:**")
                        seen = set()
                        for chunk in result["chunks"]:
                            if chunk["filename"] not in seen:
                                st.write(f"  📄 {chunk['filename']} (persona: {chunk['persona']})")
                                seen.add(chunk["filename"])
                        if result["has_conflict"]:
                            st.warning(f"⚠️ Conflict detected: {result['conflict_explanation']}")

                    st.session_state.chat_history.append({"role": "assistant", "content": answer})

                except Exception as e:
                    st.error(f"Error: {str(e)}")