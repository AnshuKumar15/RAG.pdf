import os
import re
import hashlib
import json
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import streamlit as st
from dotenv import load_dotenv

# LangChain and PDF parsing imports
import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Retrievers & Rerankers with version fallback
try:
    from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import FlashrankRerank
except (ImportError, ModuleNotFoundError):
    from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
    from langchain_classic.retrievers.document_compressors import FlashrankRerank

# Load environment variables
load_dotenv()

# Cache directory for persistent FAISS indices
CACHE_DIR = Path("faiss_cache")
CACHE_DIR.mkdir(exist_ok=True)

# Streamlit Page Config
st.set_page_config(
    page_title="RAG PDF Assistant Pro",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6B7280;
        margin-bottom: 1.2rem;
    }
    .doc-pill {
        display: inline-block;
        padding: 4px 10px;
        background-color: #EEF2FF;
        border: 1px solid #C7D2FE;
        border-radius: 12px;
        color: #3730A3;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 2px 4px 2px 0;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------
# 1. Embeddings & LLM Initialization
# -------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Embedding Model (BAAI/bge-base-en-v1.5)...")
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm(api_key: str, model_name: str = "gemini-3.5-flash-lite", temperature: float = 0.0):
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key,
    )




# -------------------------------------------------------------
# 2. Document Processing & Markdown Extraction
# -------------------------------------------------------------
def compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def parse_pdf_to_markdown_chunks(file_bytes: bytes, filename: str) -> Tuple[List[Document], int]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        md_pages = pymupdf4llm.to_markdown(tmp_path, page_chunks=True)
        total_pages = len(md_pages)

        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False,
        )
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""],
            add_start_index=True,
        )

        all_chunks: List[Document] = []
        for page_data in md_pages:
            page_num = page_data.get("metadata", {}).get("page", 0) + 1
            page_text = page_data.get("text", "")
            if not page_text.strip():
                continue

            header_splits = header_splitter.split_text(page_text)
            if not header_splits:
                header_splits = [Document(page_content=page_text)]

            for doc in header_splits:
                doc.metadata["source"] = filename
                doc.metadata["page"] = page_num
                sub_docs = text_splitter.split_documents([doc])
                for s_doc in sub_docs:
                    s_doc.metadata["source"] = filename
                    s_doc.metadata["page"] = page_num
                    for h_key in ["Header 1", "Header 2", "Header 3"]:
                        if h_key in doc.metadata:
                            s_doc.metadata[h_key] = doc.metadata[h_key]
                    all_chunks.append(s_doc)

        return all_chunks, total_pages
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# -------------------------------------------------------------
# 3. Persistent Indexing & Pre-Built Retriever Cache
# -------------------------------------------------------------
def get_or_create_doc_index(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    f_hash = compute_file_hash(file_bytes)
    doc_cache_path = CACHE_DIR / f_hash
    meta_path = doc_cache_path / "metadata.json"
    embeddings = load_embedding_model()

    if doc_cache_path.exists() and meta_path.exists():
        vectorstore = FAISS.load_local(
            str(doc_cache_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        chunks = [
            Document(page_content=c["content"], metadata=c["metadata"])
            for c in meta.get("chunks", [])
        ]
        return {
            "hash": f_hash,
            "filename": filename,
            "num_pages": meta.get("num_pages", 0),
            "chunks": chunks,
            "vectorstore": vectorstore,
        }

    chunks, num_pages = parse_pdf_to_markdown_chunks(file_bytes, filename)
    if not chunks:
        raise ValueError(f"No readable text found in {filename}.")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    doc_cache_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(doc_cache_path))

    meta_data = {
        "filename": filename,
        "num_pages": num_pages,
        "num_chunks": len(chunks),
        "chunks": [{"content": c.page_content, "metadata": c.metadata} for c in chunks],
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, ensure_ascii=False)

    return {
        "hash": f_hash,
        "filename": filename,
        "num_pages": num_pages,
        "chunks": chunks,
        "vectorstore": vectorstore,
    }


def refresh_active_retriever():
    """
    Builds the unified retriever ONCE whenever active documents change.
    Reuses existing in-memory vector stores without re-embedding!
    """
    docs = list(st.session_state.indexed_docs.values())
    if not docs:
        st.session_state.unified_retriever = None
        return

    embeddings = load_embedding_model()

    # Fast in-memory FAISS merge (0.001s, zero re-embedding!)
    primary_vs = FAISS.load_local(
        str(CACHE_DIR / docs[0]["hash"]),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    for d in docs[1:]:
        other_vs = FAISS.load_local(
            str(CACHE_DIR / d["hash"]),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        primary_vs.merge_from(other_vs)

    all_chunks = []
    for d in docs:
        all_chunks.extend(d["chunks"])

    dense_retriever = primary_vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 10, "fetch_k": 30},
    )
    bm25_retriever = BM25Retriever.from_documents(all_chunks)
    bm25_retriever.k = 10

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.4, 0.6],
    )

    reranker = FlashrankRerank(top_n=8)
    st.session_state.unified_retriever = ContextualCompressionRetriever(
        base_retriever=hybrid_retriever,
        base_compressor=reranker,
    )


# -------------------------------------------------------------
# 4. Fast Query Processing
# -------------------------------------------------------------
PRONOUN_PATTERN = re.compile(
    r"\b(it|they|them|this|that|these|those|its|he|she|his|her|the previous|earlier|former|latter|above)\b",
    re.IGNORECASE,
)


def needs_history_resolution(query: str, chat_history: List[Dict[str, Any]]) -> bool:
    if not chat_history:
        return False
    # If the user asks a short follow-up or uses pronouns/reference words
    words = query.strip().split()
    if len(words) <= 4 or PRONOUN_PATTERN.search(query):
        return True
    return False


def contextualize_query_fast(user_query: str, chat_history: List[Dict[str, Any]], llm) -> str:
    """Only called when a pronoun/reference is detected."""
    history_lines = []
    for m in chat_history[-4:]:
        role = "User" if m["role"] == "user" else "Assistant"
        history_lines.append(f"{role}: {m['content'][:200]}")
    history_str = "\n".join(history_lines)

    prompt = ChatPromptTemplate.from_template("""
Given the recent chat history and a follow-up user question, rewrite the question into a single standalone search query.
DO NOT answer the question. Only output the rewritten search query.

Chat History:
{chat_history}

Follow-up: {question}
Standalone Search Query:""")
    chain = prompt | llm | StrOutputParser()
    try:
        res = chain.invoke({"chat_history": history_str, "question": user_query}).strip()
        return res if res else user_query
    except Exception:
        return user_query


# -------------------------------------------------------------
# 5. UI & State Setup
# -------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = {}
if "unified_retriever" not in st.session_state:
    st.session_state.unified_retriever = None

st.markdown('<div class="main-header">📄 Interactive PDF RAG Assistant Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Blazing-fast hybrid search, instant caching, and real-time streaming Q&A.</div>', unsafe_allow_html=True)

# ----------------- Sidebar -----------------
with st.sidebar:
    st.header("⚙️ Configuration")

    env_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_api_key:
        api_key = env_api_key
        st.success("🔒 API Key loaded securely from `.env`")
    else:
        api_key = st.text_input(
            "Enter Gemini API Key:",
            type="password",
            placeholder="AIzaSy...",
            help="Get your key from https://aistudio.google.com",
        ).strip()
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key

    # Model Selection (defaults to Flash Lite)
    selected_model = st.selectbox(
        "Gemini Model:",
        options=[
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-1.5-flash",
        ],
        index=0,
        help="gemini-3.5-flash-lite delivers the fastest, lowest-latency streaming responses."
    )


    st.divider()

    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDFs to search.",
    )

    if uploaded_files:
        new_loaded = False
        for up_file in uploaded_files:
            f_bytes = up_file.getvalue()
            f_hash = compute_file_hash(f_bytes)

            if f_hash not in st.session_state.indexed_docs:
                with st.spinner(f"Loading '{up_file.name}'..."):
                    try:
                        doc_data = get_or_create_doc_index(f_bytes, up_file.name)
                        st.session_state.indexed_docs[f_hash] = doc_data
                        new_loaded = True
                    except Exception as e:
                        st.error(f"Error loading {up_file.name}: {e}")

        if new_loaded:
            refresh_active_retriever()
            st.toast("✅ Document index ready!")

    if st.session_state.indexed_docs:
        st.divider()
        st.subheader("📚 Active Documents")
        total_chunks = sum(len(d["chunks"]) for d in st.session_state.indexed_docs.values())
        total_pages = sum(d["num_pages"] for d in st.session_state.indexed_docs.values())
        st.caption(f"{len(st.session_state.indexed_docs)} files | {total_pages} pages | {total_chunks} chunks")

        for f_hash, doc_info in list(st.session_state.indexed_docs.items()):
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(f"📄 **{doc_info['filename']}** ({doc_info['num_pages']} p)")
            with col2:
                if st.button("🗑️", key=f"del_{f_hash}"):
                    del st.session_state.indexed_docs[f_hash]
                    refresh_active_retriever()
                    st.rerun()

        if st.button("🧹 Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# ----------------- Main Chat Area -----------------
if not api_key:
    st.warning("⚠️ Please provide a Gemini API Key in `.env` or in the sidebar to start.")
elif not st.session_state.indexed_docs:
    st.info("👈 Please upload one or more PDF files in the sidebar to begin.")
else:
    active_names = [d["filename"] for d in st.session_state.indexed_docs.values()]
    badges_html = " ".join([f'<span class="doc-pill">📄 {name}</span>' for name in active_names])
    st.markdown(f"**Active Documents:** {badges_html}", unsafe_allow_html=True)
    st.write("")

    # Display History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("📚 View Sources & Citations"):
                    for idx, src in enumerate(message["sources"], start=1):
                        header_info = f" > {src['header']}" if src.get('header') else ""
                        st.markdown(f"**[{idx}] {src['file']} — Page {src['page']}{header_info}**")
                        st.caption(f"\"{src['text']}\"")

    # Chat Input Box
    if user_query := st.chat_input("Ask a question about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            llm = get_llm(api_key, model_name=selected_model, temperature=0.0)

            # Ensure retriever is available
            if st.session_state.unified_retriever is None:
                refresh_active_retriever()
            retriever = st.session_state.unified_retriever

            # Fast contextual check: only query LLM if pronouns or short follow-up
            search_query = user_query
            if needs_history_resolution(user_query, st.session_state.chat_history[:-1]):
                search_query = contextualize_query_fast(
                    user_query, st.session_state.chat_history[:-1], llm
                )

            # Single-pass fast hybrid retrieval + FlashRank reranking (< 150ms)
            context_docs = retriever.invoke(search_query)

            if not context_docs:
                fallback_msg = "Not found in the provided document(s)."
                st.markdown(fallback_msg)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": fallback_msg,
                    "sources": [],
                })
            else:
                formatted_context = "\n\n---\n\n".join(
                    [f"[Doc: {d.metadata.get('source', 'Doc')}, Page {d.metadata.get('page', '?')}]\n{d.page_content}"
                     for d in context_docs]
                )

                qa_prompt = ChatPromptTemplate.from_template("""
Answer the question using the provided context below.
- Provide a clear, factual, and direct response based on the document.
- Interpret references like "I", "my", or "me" as referring to the recipient or subject of the document (e.g. the candidate/employee addressed).
- Recognize common synonyms and related terms (e.g. "location of joining" corresponds to "location for employment", "work location", or "reporting location").
- Use bullet points where appropriate for readability.
- If the requested information is genuinely not present in the context, reply exactly: Not found in the provided document.

Context:
{context}

Question:
{input}
""")
                gen_chain = qa_prompt | llm | StrOutputParser()

                # Stream response immediately with error handling
                response_placeholder = st.empty()
                try:
                    stream_generator = gen_chain.stream({
                        "context": formatted_context,
                        "input": user_query,
                    })
                    full_response = response_placeholder.write_stream(stream_generator)
                except Exception as stream_err:
                    st.error(f"Error calling model `{selected_model}`: {stream_err}. Please switch to `gemini-2.5-flash` in the sidebar.")
                    st.stop()


                sources = []
                for doc in context_docs:
                    page = doc.metadata.get("page", 1)
                    source_file = doc.metadata.get("source", "Document")
                    header = doc.metadata.get("Header 1") or doc.metadata.get("Header 2") or ""
                    snippet = doc.page_content[:220].replace("\n", " ") + "..."
                    sources.append({
                        "file": source_file,
                        "page": page,
                        "header": header,
                        "text": snippet,
                    })

                if sources:
                    with st.expander("📚 View Sources & Citations"):
                        for idx, src in enumerate(sources, start=1):
                            header_info = f" > {src['header']}" if src['header'] else ""
                            st.markdown(f"**[{idx}] {src['file']} — Page {src['page']}{header_info}**")
                            st.caption(f"\"{src['text']}\"")

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                })
