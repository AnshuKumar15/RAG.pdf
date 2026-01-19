# RAG PDF (Notebook)

This is a simple, notebook-first RAG demo: pick a PDF in this folder, ask a question, and get an answer grounded in the document.

Under the hood it uses LangChain with a hybrid retriever (FAISS for dense search + BM25 for keyword search), plus optional Flashrank reranking, and Gemini for the final response.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set your Gemini key (or just run the notebook cell that asks for it):

```powershell
$env:GEMINI_API_KEY="YOUR_KEY_HERE"
```

## Run it

Open `RAG(pdf).ipynb` in VS Code and run the cells in order.

Want to use a different PDF? Change the `PDF_PATH` line:

```python
PDF_PATH = Path("TheBharatWay.pdf")
```

## Quick notes

- `.env` is ignored by git (don’t commit API keys).
- If `flashrank` gives you install/runtime trouble, you can skip reranking and still get good results.