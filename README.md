# 📄 Hybrid RAG PDF System

An advanced **Hybrid Retrieval-Augmented Generation (RAG)** pipeline designed for multi-document PDF question-answering with zero hallucinations, sub-second retrieval, and verifiable source citations.

---

## 🌟 Key Architecture Highlights

* **📑 Structure-Aware Markdown Parsing**: Uses `pymupdf4llm` to preserve PDF headers (`#`, `##`) and table structures (`| col |`).
* **✂️ Token-Aware Hierarchical Chunking**: Uses `tiktoken` (1,000 tokens, 200 overlap) combined with `MarkdownHeaderTextSplitter`.
* **🧠 High-Performance Dense Embeddings**: `BAAI/bge-base-en-v1.5` with unit vector normalization.
* **⚡ Persistent FAISS Index Cache**: Automatically caches vector indices to disk (`faiss_cache/`) based on document SHA-256 hashes for instant loading (< 0.1s).
* **🔍 Hybrid Retrieval**: Combines **BM25 keyword search** (40%) and **FAISS MMR dense search** (60%) via Reciprocal Rank Fusion.
* **🎯 Second-Stage Neural Reranking**: Compresses 30 candidate chunks down to the top 8 highest-signal contexts using `FlashRank`.
* **💬 Conversational Memory & Pronoun Resolution**: Intelligently reformulates follow-up queries using chat history.
* **🛡️ Guardrailed Generation**: Powered by **Google Gemini Flash** with `temperature=0`, synonym intelligence, and strict factual grounding.

---

## 📁 Repository Structure

```
RAG-PDF-System/
├── app.py                      # 🌟 Production Application (Streaming, Hybrid Search, Caching)
├── DOCUMENTATION.md            # 📚 Technical Architecture, Revision Notes & Interview Q&A
├── README.md                   # 📖 Project Overview & Quickstart Guide
├── requirements.txt            # 📦 Python Dependencies
├── .env.example                # 🔒 Secret Template
├── .gitignore                  # 🛡️ Git Protection (ignores .env and faiss_cache/)
└── notebooks/
    └── rag_prototype.ipynb     # 🧪 Initial Research & Proof-of-Concept Exploration
```

---

## 🚀 Getting Started

### 1. Environment Setup

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

*(Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey)).*

### 3. Run the Application

```powershell
streamlit run app.py
```

---

## 📖 Deep-Dive Documentation & Interview Revision Notes

For an in-depth component-by-component breakdown, architecture diagrams, and **10 high-frequency RAG interview questions with detailed answers**, see:

👉 **[DOCUMENTATION.md](DOCUMENTATION.md)**