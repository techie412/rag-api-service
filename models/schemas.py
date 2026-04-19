from pydantic import BaseModel, Field


# ─── UPLOAD RESPONSE ──────────────────────────────────────────────────────────
# Returned after a document is uploaded successfully.
# User will see how many chunks were created from their document.

class UploadResponse(BaseModel):
    doc_id: str          # unique ID we generated for this document (UUID)
    doc_name: str        # original filename e.g. "company_handbook.txt"
    total_chunks: int    # how many chunks the document was split into
    message: str         # human readable confirmation message


# ─── QUERY REQUEST ────────────────────────────────────────────────────────────
# What the user sends when they want to ask a question.
# Field() lets us add descriptions and default values with validation.

class QueryRequest(BaseModel):
    query: str = Field(
        ...,                           # ... means this field is required
        min_length=3,                  # question must be at least 3 characters
        description="The question to ask about your documents"
    )
    top_k: int = Field(
        default=5,                     # retrieve 5 chunks by default
        ge=1,                          # must be at least 1
        le=20,                         # maximum 20 chunks
        description="Number of chunks to retrieve from the vector store"
    )


# ─── CHUNK RESULT ─────────────────────────────────────────────────────────────
# Represents a single chunk that was retrieved from ChromaDB.
# Returned as part of QueryResponse so user can see what sources were used.

class ChunkResult(BaseModel):
    chunk_index: int     # position of this chunk in the original document
    doc_name: str        # which document this chunk came from
    doc_id: str          # unique ID of the document
    score: float         # similarity score — 1.0 = perfect match, 0.0 = no match
    text: str            # the actual chunk text that was retrieved


# ─── QUERY RESPONSE ───────────────────────────────────────────────────────────
# What the user receives after asking a question.
# Contains both the LLM answer and the source chunks used to generate it.

class QueryResponse(BaseModel):
    query: str               # echo back the original question
    answer: str              # Claude's answer based on retrieved chunks
    sources: list[ChunkResult]  # the chunks Claude used to answer


# ─── DOCUMENT INFO ────────────────────────────────────────────────────────────
# Represents one document in the list documents endpoint.

class DocumentInfo(BaseModel):
    doc_id: str
    doc_name: str
    total_chunks: int


# ─── DELETE RESPONSE ──────────────────────────────────────────────────────────
# Returned after a document is deleted.

class DeleteResponse(BaseModel):
    doc_id: str
    chunks_deleted: int
    message: str
