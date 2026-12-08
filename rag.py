"""RAG logic: PDF reading, chunking, embeddings, vector search, LLM answer."""
import os
import uuid

import chromadb
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBED_MODEL = "all-MiniLM-L6-v2"

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions ONLY using the provided context. "
    "Always cite the source like (file.pdf, page 3). "
    "If the answer is not in the context, reply exactly: "
    "'I could not find this in the document.' "
    "Do not make up information."
)

_embedder = None
_client = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_client():
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY nahi mili. .env file mein GROQ_API_KEY=... likho."
            )
        _client = Groq(api_key=key)
    return _client


def read_pdf(file):
    """Return list of (page_number, text) for a PDF."""
    reader = PdfReader(file)
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def chunk_text(text, size=800, overlap=150):
    """Split text into overlapping chunks."""
    if overlap >= size:
        overlap = size // 4
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_index(files, chunk_size=800, overlap=150):
    """Read PDFs, chunk, embed and store in an in-memory ChromaDB collection."""
    db = chromadb.Client()
    col = db.create_collection(name=f"docs_{uuid.uuid4().hex}")
    docs, metas, ids = [], [], []
    for f in files:
        for page_no, text in read_pdf(f):
            for chunk in chunk_text(text, chunk_size, overlap):
                if chunk.strip():
                    docs.append(chunk)
                    metas.append({"source": f.name, "page": page_no})
                    ids.append(str(uuid.uuid4()))
    if not docs:
        raise ValueError(
            "PDF se koi text nahi nikla. Shayad scanned PDF hai (OCR chahiye)."
        )
    embeddings = get_embedder().encode(docs).tolist()
    col.add(documents=docs, embeddings=embeddings, metadatas=metas, ids=ids)
    return col, len(docs)


def answer(col, question, history=None, k=4):
    """Retrieve top-k chunks and ask the LLM. Returns (answer, sources)."""
    q_emb = get_embedder().encode([question]).tolist()
    res = col.query(query_embeddings=q_emb, n_results=k)
    docs, metas = res["documents"][0], res["metadatas"][0]

    context = "\n\n".join(
        f"[{m['source']} - page {m['page']}]\n{d}" for d, m in zip(docs, metas)
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # last few turns so follow-up questions make sense
    for m in (history or [])[-6:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    )

    resp = get_client().chat.completions.create(
        model=MODEL, temperature=0, messages=messages
    )
    sources = [
        {"source": m["source"], "page": m["page"], "text": d}
        for d, m in zip(docs, metas)
    ]
    return resp.choices[0].message.content, sources
