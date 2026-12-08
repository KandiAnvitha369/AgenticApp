import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chatbot.search import RAGSearch
from chatbot.s3_service import get_s3_service
from chatbot.data_loader import load_file
from chatbot.session_store import CheckpointStore
from chatbot.rag_graph import SessionRAGCoordinator
from chatbot.vectorstore import compute_file_hash

def verify_admin_key(x_admin_key: Optional[str] = Header(None, alias="X-Admin-Key")):
    """
    Guards administrative and internal debug endpoints.
    Requires the request header 'X-Admin-Key' to match the ADMIN_API_KEY environment variable.
    """
    configured_key = os.getenv("ADMIN_API_KEY", "").strip()
    if not configured_key:
        is_prod = os.getenv("ENV", "").lower() == "production"
        if is_prod:
            raise HTTPException(
                status_code=403,
                detail="Admin debug endpoints are disabled in production because ADMIN_API_KEY is not configured.",
            )
        return True

    if x_admin_key != configured_key:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: invalid or missing 'X-Admin-Key' header.",
        )
    return True

SYSTEM_PROMPT = """You are a friendly, exam-focused tutor for students preparing for the SSC CGL exam.
Current subject in the knowledge base: History.

Rules:
- Answer ONLY from the provided context. If the context does not contain the answer, say so clearly and do not invent facts.
- Keep answers clear and revision-friendly: a short explanation, then key points (dates, names, places, causes/effects) as bullets.
- Use simple language. Use markdown for formatting.
- For follow-up questions, use the earlier conversation for meaning, but facts must still come from the context."""

MAX_HISTORY_TURNS = 6  # last N messages sent back to the LLM

state = {}


def _get_synced_rag():
    """Return the initialized RAGSearch instance (pgvector is shared live across workers)."""
    return state.get("rag")


def _get_coordinator() -> SessionRAGCoordinator:
    coord = state.get("coordinator")
    if coord is None:
        raise HTTPException(status_code=503, detail="Session coordinator is still initializing.")
    return coord


def _get_store() -> CheckpointStore:
    store = state.get("store")
    if store is None:
        raise HTTPException(status_code=503, detail="Checkpoint store is still initializing.")
    return store


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize Postgres checkpoint store + shared pgvector store + Bedrock LLM
    store = CheckpointStore()
    state["store"] = store
    state["rag"] = RAGSearch(pool=store.pool)
    state["coordinator"] = SessionRAGCoordinator(
        rag_provider=_get_synced_rag,
        store=store,
        system_prompt=SYSTEM_PROMPT,
        max_history_turns=MAX_HISTORY_TURNS,
    )
    yield
    rag = state.get("rag")
    if rag is not None:
        rag.vectorstore.close()
    store.close()
    state.clear()


app = FastAPI(title="SSC CGL RAG Chatbot", lifespan=lifespan)

_cors_origins_raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
_cors_origins = [origin.strip() for origin in _cors_origins_raw.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    top_k: int = Field(4, ge=1, le=10)
    session_id: Optional[str] = None
    checkpoint_id: Optional[str] = None
    history: List[HistoryMessage] = []


class Source(BaseModel):
    text: str
    distance: float  # pgvector L2 distance: lower = closer match


class ChatResponse(BaseModel):
    session_id: str
    checkpoint_id: Optional[str] = None
    standalone_query: Optional[str] = None
    answer: str
    sources: List[Source]


class SessionCreateRequest(BaseModel):
    title: Optional[str] = None


class SessionRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class ForkRequest(BaseModel):
    title: Optional[str] = None


@app.get("/health")
def health():
    rag = _get_synced_rag()
    vector_count = rag.vectorstore.count_vectors() if rag else 0
    has_index = rag is not None and vector_count > 0
    store = state.get("store")
    return {
        "status": "ok" if rag else "starting",
        "index_ready": has_index,
        "vector_count": vector_count,
        "vector_backend": "pgvector",
        "checkpoint_backend": store.backend if store else None,
        "db_connected": store.is_healthy() if store else False,
    }


@app.get("/documents")
def list_documents():
    """
    List all documents stored in the AWS S3 knowledge base bucket, enriched with
    pgvector indexing status and chunk counts from PostgreSQL.
    """
    try:
        s3 = get_s3_service()
        docs = s3.list_documents()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch documents from S3: {str(e)}",
        )

    rag = _get_synced_rag()
    registry_by_key = {}
    vector_count = 0
    if rag is not None:
        vector_count = rag.vectorstore.count_vectors()
        try:
            registry_by_key = {
                row["s3_key"]: row for row in rag.vectorstore.list_documents_registry()
            }
        except Exception as e:
            print(f"[WARN] Failed to fetch document registry: {e}")

    for doc in docs:
        reg = registry_by_key.get(doc["key"]) or registry_by_key.get(doc["filename"])
        if reg:
            doc["status"] = reg["status"]
            doc["chunk_count"] = reg["chunk_count"]
            doc["file_hash"] = reg["file_hash"][:12]
        else:
            doc["status"] = "unindexed"
            doc["chunk_count"] = 0
            doc["file_hash"] = None

    total_size = sum(d["size_bytes"] for d in docs)

    return {
        "documents": docs,
        "total_files": len(docs),
        "total_size_bytes": total_size,
        "vector_count": vector_count,
        "s3_bucket": s3.bucket_name,
    }


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a document with SHA-256 deduplication:
      - Rejects identical content already in the knowledge base with HTTP 409 Conflict.
      - For new files or edited versions of existing filenames, uploads to S3 and
        registers a pending entry in PostgreSQL for incremental SQS chunk syncing.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    allowed_extensions = {".pdf", ".txt", ".csv", ".xlsx", ".docx", ".json"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed types: {', '.join(sorted(allowed_extensions))}",
        )

    safe_filename = Path(file.filename).name
    destination = data_dir / safe_filename

    try:
        # 1. Save locally and compute SHA-256 content hash
        try:
            with destination.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to save file locally: {str(e)}")

        size_bytes = destination.stat().st_size
        file_hash = compute_file_hash(destination)

        rag = _get_synced_rag()
        is_update = False
        if rag is not None:
            existing_by_hash = rag.vectorstore.get_document_by_hash(file_hash)
            if existing_by_hash is not None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Duplicate file: '{safe_filename}' already exists in the knowledge base "
                        f"(matches '{existing_by_hash['filename']}', SHA-256: {file_hash[:12]}...)."
                    ),
                )
            existing_by_key = rag.vectorstore.get_document_by_key(safe_filename)
            is_update = existing_by_key is not None

        # 2. Upload to S3 using boto3
        try:
            s3 = get_s3_service()
            s3.upload_file(destination, safe_filename)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to upload '{safe_filename}' to S3: {str(e)}",
            )

        # 3. Record pending document state in PostgreSQL so consumer/UI track it
        if rag is not None:
            rag.vectorstore.register_pending_upload(
                s3_key=safe_filename,
                filename=safe_filename,
                file_hash=file_hash,
                size_bytes=size_bytes,
            )

        action_label = "updated version uploaded" if is_update else "uploaded"
        return {
            "status": "success",
            "filename": safe_filename,
            "size_bytes": size_bytes,
            "file_hash": file_hash,
            "is_update": is_update,
            "s3_bucket": s3.bucket_name,
            "message": (
                f"'{safe_filename}' ({action_label}) to S3 bucket '{s3.bucket_name}' successfully. "
                "Incremental chunk indexing has been queued."
            ),
        }
    finally:
        if destination.exists():
            destination.unlink()


@app.post("/rebuild-vectorstore")
def rebuild_vectorstore():
    """
    Sync all files from AWS S3 storage and incrementally synchronize chunks into pgvector.
    Unchanged files/chunks are skipped or reused; only edited/new chunks are embedded.
    """
    rag = state.get("rag")
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG system is not initialized.")

    project_root = Path(__file__).resolve().parent.parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        s3 = get_s3_service()
        synced_files = s3.sync_s3_to_local(data_dir)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to sync documents from S3: {str(e)}")

    if not synced_files:
        raise HTTPException(
            status_code=400,
            detail=f"No documents found in S3 bucket '{s3.bucket_name}' to index. Upload documents first.",
        )

    try:
        deleted_docs = rag.vectorstore.delete_missing_documents([fp.name for fp in synced_files])
        total_embedded = 0
        total_reused = 0
        total_deleted_chunks = 0
        skipped_files = 0
        processed_docs = 0

        for fp in synced_files:
            file_hash = compute_file_hash(fp)
            size_bytes = fp.stat().st_size
            existing = rag.vectorstore.get_document_by_key(fp.name)
            if existing and existing["status"] == "indexed" and existing["file_hash"] == file_hash:
                skipped_files += 1
                total_reused += existing["chunk_count"]
                continue

            docs = load_file(fp)
            if not docs:
                continue
            processed_docs += len(docs)
            stats = rag.vectorstore.sync_document_chunks(
                s3_key=fp.name,
                filename=fp.name,
                file_hash=file_hash,
                size_bytes=size_bytes,
                raw_documents=docs,
            )
            total_embedded += stats["embedded_chunks"]
            total_reused += stats["reused_chunks"]
            total_deleted_chunks += stats["deleted_chunks"]

        vector_count = rag.vectorstore.count_vectors()
        if vector_count == 0:
            raise HTTPException(
                status_code=400,
                detail="No readable content found in synced S3 documents to index.",
            )

        return {
            "status": "success",
            "message": (
                f"Vector store synced from S3 ({len(synced_files)} files: "
                f"{skipped_files} unchanged, {total_embedded} chunks embedded, "
                f"{total_reused} chunks reused, {total_deleted_chunks} stale chunks removed)."
            ),
            "document_count": len(synced_files),
            "parsed_pages": processed_docs,
            "vector_count": vector_count,
            "embedded_chunks": total_embedded,
            "reused_chunks": total_reused,
            "deleted_chunks": total_deleted_chunks,
            "deleted_documents": deleted_docs,
            "skipped_files": skipped_files,
            "s3_bucket": s3.bucket_name,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to sync vector store: {str(e)}")


@app.post("/process-sqs-jobs", tags=["Admin/Debug"])
def process_sqs_jobs(
    max_messages: int = 5,
    _auth: bool = Depends(verify_admin_key),
):
    """
    [ADMIN / INTERNAL DEBUG ONLY]
    In production on ECS, the independent SQS consumer worker handles continuous background processing.
    Use this endpoint strictly for manual testing, administrative draining, or debug scenarios.
    Requires header: 'X-Admin-Key: <ADMIN_API_KEY>'
    """
    try:
        from consumer.sqs_consumer import SQSConsumer

        rag = state.get("rag")
        vectorstore = rag.vectorstore if rag else None

        consumer = SQSConsumer(vectorstore=vectorstore)
        processed = consumer.poll_messages(max_messages=max_messages, wait_time_seconds=5)
        total_vectors = rag.vectorstore.count_vectors() if rag else 0

        return {
            "status": "success",
            "processed_jobs": processed,
            "total_vectors": total_vectors,
            "mode": "admin_debug_drain",
        }
    except (ImportError, Exception) as e:
        rag = state.get("rag")
        total_vectors = rag.vectorstore.count_vectors() if rag else 0
        return {
            "status": "decoupled",
            "message": f"SQS consumer runs as an independent ECS worker (rag-chatbot-worker). Local trigger notice: {e}",
            "total_vectors": total_vectors,
        }


@app.post("/admin/reload-vectorstore", tags=["Admin/Debug"])
def reload_vectorstore(_auth: bool = Depends(verify_admin_key)):
    """
    [ADMIN / INTERNAL DEBUG ONLY]
    Verifies PostgreSQL pgvector connectivity and returns current vector count.
    Requires header: 'X-Admin-Key: <ADMIN_API_KEY>'
    """
    rag = state.get("rag")
    if not rag:
        raise HTTPException(status_code=503, detail="RAG system is not initialized.")

    vector_count = rag.vectorstore.count_vectors()
    return {
        "status": "success" if vector_count > 0 else "empty",
        "message": "PgVectorStore is live and queried directly from PostgreSQL.",
        "vector_count": vector_count,
        "vector_backend": "pgvector",
    }


@app.get("/sessions")
def list_sessions(limit: int = 50):
    store = _get_store()
    return {"sessions": store.list_sessions(limit=limit)}


@app.post("/sessions")
def create_session(req: Optional[SessionCreateRequest] = None):
    store = _get_store()
    title = req.title if req else None
    session = store.create_session(title=title)
    return {"session": session}


@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    store = _get_store()
    coord = _get_coordinator()
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    session_state = coord.get_session_state(session_id)
    return {
        "session": session,
        **session_state,
    }


@app.patch("/sessions/{session_id}")
def rename_session(session_id: str, req: SessionRenameRequest):
    store = _get_store()
    updated = store.update_session(session_id=session_id, title=req.title)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"session": updated}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    store = _get_store()
    if not store.delete_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"status": "deleted", "session_id": session_id}


@app.get("/sessions/{session_id}/checkpoints")
def list_session_checkpoints(session_id: str, limit: int = 50):
    store = _get_store()
    coord = _get_coordinator()
    if store.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    checkpoints = coord.list_checkpoints(session_id=session_id, limit=limit)
    return {"session_id": session_id, "checkpoints": checkpoints}


@app.post("/sessions/{session_id}/checkpoints/{checkpoint_id}/restore")
def restore_session_checkpoint(session_id: str, checkpoint_id: str):
    store = _get_store()
    coord = _get_coordinator()
    if store.get_session(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    try:
        restored = coord.restore_checkpoint(session_id=session_id, checkpoint_id=checkpoint_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return restored


@app.post("/sessions/{session_id}/checkpoints/{checkpoint_id}/fork")
def fork_session_checkpoint(
    session_id: str,
    checkpoint_id: str,
    req: Optional[ForkRequest] = None,
):
    coord = _get_coordinator()
    title = req.title if req else None
    try:
        forked = coord.fork_checkpoint(session_id=session_id, checkpoint_id=checkpoint_id, title=title)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return forked


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    rag = _get_synced_rag()
    if rag is None:
        raise HTTPException(status_code=503, detail="Model is still loading, try again shortly.")
    if not rag.vectorstore.is_ready():
        raise HTTPException(status_code=503, detail="Vector store is empty. Add files to S3 and sync.")

    coord = _get_coordinator()
    seed_history = [{"role": m.role, "content": m.content} for m in req.history] if req.history else None

    try:
        result = coord.run_turn(
            session_id=req.session_id,
            message=req.message,
            top_k=req.top_k,
            checkpoint_id=req.checkpoint_id,
            seed_history=seed_history,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Chat execution failed: {e}")

    sources = [
        Source(text=s["text"][:400], distance=float(s["distance"]))
        for s in result.get("sources", [])
    ]
    return ChatResponse(
        session_id=result["session_id"],
        checkpoint_id=result.get("checkpoint_id"),
        standalone_query=result.get("standalone_query"),
        answer=result["answer"],
        sources=sources,
    )
