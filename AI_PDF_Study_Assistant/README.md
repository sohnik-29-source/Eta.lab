# AI PDF Study Assistant

## Quick start (Windows)

1. Install Python 3.10 or newer.
2. Extract this ZIP file.
3. Open the extracted `AI_PDF_Study_Assistant` folder in VS Code.
4. Open Terminal in VS Code and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

5. Your browser should open the app. If it does not, visit http://localhost:8501.

You can also double-click `run.bat` after installing the requirements.

## Features
- Upload one or multiple text-based PDFs
- Extract PDF text and split into overlapping chunks
- Search relevant chunks using TF-IDF and cosine similarity
- Ask document-grounded questions with file/page references
- Optional Ollama local LLM integration
- Extractive summary and revision prompts
- Download summary and practice questions

## Optional Ollama mode
Install Ollama from https://ollama.com/download, then in a terminal run:

```bash
ollama pull llama3.2
ollama serve
```

Keep Ollama running. In the app sidebar, enable "Use Ollama for generated answers" and use model `llama3.2`.

If Ollama is unavailable, the app falls back to showing retrieved passages from the PDFs.

## Important
This is a working capstone prototype, not a guarantee of perfect answers. Scanned PDFs require OCR. The default retrieval uses TF-IDF (not FAISS); this keeps the first demo lightweight and easier to install. You can extend it with LangChain, embeddings and FAISS after the demonstration.
