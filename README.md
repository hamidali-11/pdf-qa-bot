# 📄 Chat with Your Documents (PDF Q&A Bot)

A RAG (Retrieval-Augmented Generation) chatbot. Upload one or more PDFs, ask questions,
and get answers that cite the source file and page number.

## Features
- Multiple PDF upload
- Page-wise text extraction and overlapping chunking
- Local embeddings (sentence-transformers), no cost
- Vector search with ChromaDB
- Answers from Groq LLM (Llama 3.3 70B) grounded only in the document
- Source page citations plus retrieved snippets
- Chat history, so follow-up questions work
- Adjustable chunk size, overlap and top-K from the UI
- Says "I could not find this in the document" when the answer is missing

## Architecture
```
PDF upload -> extract text (per page) -> chunk (with overlap)
 -> embeddings -> ChromaDB

Question -> embedding -> top-K similar chunks
 -> chunks + question + history -> LLM -> answer + page citations
```

## Tech Stack
Python, Streamlit, pypdf, sentence-transformers (all-MiniLM-L6-v2), ChromaDB, Groq API

## Installation
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```
1. Get a free API key from https://console.groq.com
2. Copy `.env.example` to `.env` and paste your key.
   Also add this line to `.env`: `GROQ_MODEL=openai/gpt-oss-120b`
3. Run:
```bash
streamlit run app.py
```

## Usage
1. Upload PDF(s) in the sidebar and click **Process Documents**.
2. Ask questions in the chat box.
3. Open **Sources** under each answer to see the pages used.

## Screenshots

### Answer with sources
![Answer with sources](screenshots/screenshot1.jpeg.jpeg)

### Follow-up question using chat history
![Chat history](screenshots/screenshot2.jpeg.jpeg)

### Question not in the document
![Not found](screenshots/screenshot3.jpeg.jpeg)

## Limitations and Future Work
- Scanned PDFs need OCR (e.g. pytesseract); not supported yet.
- The index lives in memory, so it resets when the app restarts.
- Future: streaming answers, persistent vector DB, table/image understanding.
