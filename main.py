import os
import uuid

import PyPDF2
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from models.schemas import (
    DeleteResponse,
    DocumentInfo,
    QueryRequest,
    QueryResponse,
    ChunkResult,
    UploadResponse,
)
from services.chunker import RecursiveChunker
from services.embedder import Embedder
from services.llm import LLMService
from services.vector_store import VectorStore

# Load ANTHROPIC_API_KEY and other variables from .env file into os.environ
# Must be called before initializing LLMService since it reads the key
load_dotenv()

# ─── APP SETUP ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG API",
    description="Upload documents and ask questions about them using AI",
    version="1.0.0",
)

# ─── INITIALIZE SERVICES ──────────────────────────────────────────────────────
# These are created once when the server starts — not on every request.
# This is important because loading the embedding model takes 1-2 seconds.
# We read config from .env so behaviour can be changed without touching code.

CHROMA_DIR      = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "200"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

chunker      = RecursiveChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
embedder     = Embedder(model_name=EMBEDDING_MODEL)
vector_store = VectorStore(persist_dir=CHROMA_DIR)
llm          = LLMService()

# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def extract_text(filename: str, file_bytes: bytes) -> str:
    # Extract raw text depending on file type
    if filename.lower().endswith(".pdf"):
        import io
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        # Loop through every page and join the text
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    # For .txt and all other files — decode bytes to string
    return file_bytes.decode("utf-8", errors="ignore")

# ─── ENDPOINTS ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    # Simple health check — also shows how many chunks are stored
    return {
        "status": "ok",
        "total_chunks_in_db": vector_store.total_chunks(),
    }


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a .txt or .pdf file.
    The file will be chunked, embedded, and stored in ChromaDB.
    """
    # Step 1 — read the raw bytes from the uploaded file
    file_bytes = await file.read()

    # Step 2 — extract plain text from the file
    text = extract_text(file.filename, file_bytes)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract any text from the file.")

    # Step 3 — split text into overlapping chunks using recursive strategy
    chunks = chunker.chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no chunks.")

    # Step 4 — convert all chunk texts into vectors in one batch call
    # We extract just the text strings for the embedder
    chunk_texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.embed_many(chunk_texts)

    # Step 5 — generate a unique ID for this document and save to ChromaDB
    doc_id = str(uuid.uuid4())
    vector_store.save(
        doc_id=doc_id,
        doc_name=file.filename,
        chunks=chunks,
        embeddings=embeddings,
    )

    return UploadResponse(
        doc_id=doc_id,
        doc_name=file.filename,
        total_chunks=len(chunks),
        message=f"Document uploaded and stored in {len(chunks)} chunks.",
    )


@app.post("/documents/text", response_model=UploadResponse)
async def upload_text(
    text: str = Form(...),
    name: str = Form(default="untitled.txt"),
):
    """
    Add raw text directly without uploading a file.
    Useful for testing or programmatic ingestion.
    """
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    chunks = chunker.chunk_text(text)
    embeddings = embedder.embed_many([c["text"] for c in chunks])

    doc_id = str(uuid.uuid4())
    vector_store.save(
        doc_id=doc_id,
        doc_name=name,
        chunks=chunks,
        embeddings=embeddings,
    )

    return UploadResponse(
        doc_id=doc_id,
        doc_name=name,
        total_chunks=len(chunks),
        message=f"Text stored in {len(chunks)} chunks.",
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Ask a question. Returns Claude's answer + the source chunks used.

    Flow:
      1. Embed the query into a vector
      2. Search ChromaDB for the top_k most similar chunks
      3. Pass chunks + query to Claude
      4. Return the answer and sources
    """
    # Step 1 — embed the user's question into a vector
    query_vector = embedder.embed_one(request.query)

    # Step 2 — find the most relevant chunks from ChromaDB
    results = vector_store.search(
        query_embedding=query_vector,
        top_k=request.top_k,
    )

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No relevant chunks found. Try uploading a document first.",
        )

    # Step 3 — call Claude with the retrieved chunks and the query
    answer = llm.get_answer(query=request.query, chunks=results)

    # Step 4 — build the sources list so user can see where answer came from
    sources = [
        ChunkResult(
            chunk_index=r["chunk_index"],
            doc_name=r["doc_name"],
            doc_id=r["doc_id"],
            score=r["score"],
            text=r["text"],
        )
        for r in results
    ]

    return QueryResponse(
        query=request.query,
        answer=answer,
        sources=sources,
    )


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    """
    List all documents currently stored in ChromaDB.
    """
    return vector_store.list_documents()


@app.delete("/documents/{doc_id}", response_model=DeleteResponse)
def delete_document(doc_id: str):
    """
    Delete a document and all its chunks from ChromaDB.
    """
    deleted_count = vector_store.delete_document(doc_id)

    if deleted_count == 0:
        raise HTTPException(status_code=404, detail="Document not found.")

    return DeleteResponse(
        doc_id=doc_id,
        chunks_deleted=deleted_count,
        message=f"Deleted {deleted_count} chunks for document {doc_id}.",
    )
