import hashlib
import os
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from dotenv import load_dotenv
from psycopg_pool import ConnectionPool

from chatbot.embedding import EmbeddingPipeline, embed_text

_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=_env_path)
load_dotenv()

DEFAULT_DATABASE_URL = "postgresql://user:password@localhost:5432/personaldb"


def compute_file_hash(file_path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file using streaming 64 KB reads."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def compute_chunk_hash(text: str) -> str:
    """Compute SHA-256 hex digest of a text chunk."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_vector(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vec) + "]"


class PgVectorStore:
    """
    PostgreSQL + pgvector store for document metadata, deduplication, and
    chunk-level incremental vector synchronization.

    Tables:
      - documents(doc_id, s3_key, filename, file_hash, size_bytes, status, chunk_count, ...)
      - document_chunks(vector_id, doc_id, chunk_index, chunk_hash, content, embedding, ...)
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,  # kept for signature compatibility
        embedding_dims: Optional[int] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        database_url: Optional[str] = None,
        pool: Optional[ConnectionPool] = None,
        **kwargs,
    ):
        self.persist_dir = persist_dir or os.getenv("FAISS_PERSIST_DIR", "pgvector")
        self.embedding_dims = int(embedding_dims or os.getenv("EMBEDDING_DIMS", "384"))
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.database_url = (
            database_url
            or os.getenv("DATABASE_URL")
            or os.getenv("POSTGRES_URI")
            or DEFAULT_DATABASE_URL
        )

        self._owns_pool = pool is None
        self.pool = pool or ConnectionPool(
            conninfo=self.database_url,
            min_size=1,
            max_size=10,
            kwargs={"autocommit": True, "prepare_threshold": 0},
            open=True,
        )

        self.ensure_schema()
        print(f"[INFO] PgVectorStore initialized (dims={self.embedding_dims})")

    def ensure_schema(self) -> None:
        """Create pgvector extension, documents table, and document_chunks table."""
        dims = int(self.embedding_dims)
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        s3_key TEXT NOT NULL UNIQUE,
                        filename TEXT NOT NULL,
                        file_hash TEXT NOT NULL,
                        size_bytes BIGINT NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'pending',
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_documents_file_hash ON documents (file_hash);"
                )
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        vector_id BIGSERIAL PRIMARY KEY,
                        doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                        chunk_index INTEGER NOT NULL,
                        chunk_hash TEXT NOT NULL,
                        content TEXT NOT NULL,
                        embedding vector({dims}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );
                    """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id ON document_chunks (doc_id);"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_hash ON document_chunks (doc_id, chunk_hash);"
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
                    ON document_chunks USING hnsw (embedding vector_l2_ops);
                    """
                )

    @staticmethod
    def _doc_row_to_dict(row: tuple) -> Dict[str, Any]:
        return {
            "doc_id": row[0],
            "s3_key": row[1],
            "filename": row[2],
            "file_hash": row[3],
            "size_bytes": int(row[4] or 0),
            "status": row[5],
            "chunk_count": int(row[6] or 0),
            "created_at": row[7].isoformat() if row[7] else None,
            "updated_at": row[8].isoformat() if row[8] else None,
        }

    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """Look up a document record by its SHA-256 file hash."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, s3_key, filename, file_hash, size_bytes, status, chunk_count, created_at, updated_at
                    FROM documents
                    WHERE file_hash = %s
                    LIMIT 1;
                    """,
                    (file_hash,),
                )
                row = cur.fetchone()
        return self._doc_row_to_dict(row) if row else None

    def get_document_by_key(self, s3_key: str) -> Optional[Dict[str, Any]]:
        """Look up a document record by its S3 key."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, s3_key, filename, file_hash, size_bytes, status, chunk_count, created_at, updated_at
                    FROM documents
                    WHERE s3_key = %s
                    LIMIT 1;
                    """,
                    (s3_key,),
                )
                row = cur.fetchone()
        return self._doc_row_to_dict(row) if row else None

    def list_documents_registry(self) -> List[Dict[str, Any]]:
        """Return all registered documents ordered by filename."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT doc_id, s3_key, filename, file_hash, size_bytes, status, chunk_count, created_at, updated_at
                    FROM documents
                    ORDER BY LOWER(filename) ASC;
                    """
                )
                rows = cur.fetchall()
        return [self._doc_row_to_dict(r) for r in rows]

    def register_pending_upload(
        self,
        s3_key: str,
        filename: str,
        file_hash: str,
        size_bytes: int,
    ) -> Dict[str, Any]:
        """Record or update a document upload as 'pending' before async worker indexing."""
        new_id = uuid.uuid4().hex
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (doc_id, s3_key, filename, file_hash, size_bytes, status)
                    VALUES (%s, %s, %s, %s, %s, 'pending')
                    ON CONFLICT (s3_key) DO UPDATE
                    SET filename = EXCLUDED.filename,
                        file_hash = EXCLUDED.file_hash,
                        size_bytes = EXCLUDED.size_bytes,
                        status = 'pending',
                        updated_at = NOW()
                    RETURNING doc_id, s3_key, filename, file_hash, size_bytes, status, chunk_count, created_at, updated_at;
                    """,
                    (new_id, s3_key, filename, file_hash, size_bytes),
                )
                row = cur.fetchone()
        return self._doc_row_to_dict(row)

    def delete_missing_documents(self, active_s3_keys: Sequence[str]) -> int:
        """Delete documents (and cascaded chunks) whose s3_key is no longer in S3."""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                if not active_s3_keys:
                    cur.execute("DELETE FROM documents RETURNING doc_id;")
                else:
                    cur.execute(
                        "DELETE FROM documents WHERE NOT (s3_key = ANY(%s)) RETURNING doc_id;",
                        (list(active_s3_keys),),
                    )
                deleted = cur.fetchall()
        return len(deleted)

    def sync_document_chunks(
        self,
        s3_key: str,
        filename: str,
        file_hash: str,
        size_bytes: int,
        raw_documents: List[Any],
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Synchronize a single document into pgvector using chunk-level SHA-256 diffing:
          - Skips entirely if the document is already indexed with the same file_hash.
          - Reuses unchanged chunks (no re-embedding API call).
          - Deletes removed/edited-out chunk vector_ids.
          - Embeds and inserts only new or modified chunks.
        """
        existing_doc = self.get_document_by_key(s3_key)
        if (
            not force
            and existing_doc is not None
            and existing_doc["status"] == "indexed"
            and existing_doc["file_hash"] == file_hash
        ):
            return {
                "doc_id": existing_doc["doc_id"],
                "s3_key": s3_key,
                "skipped": True,
                "reason": "already_indexed",
                "total_chunks": existing_doc["chunk_count"],
                "reused_chunks": existing_doc["chunk_count"],
                "embedded_chunks": 0,
                "deleted_chunks": 0,
            }

        pipeline = EmbeddingPipeline(
            dimensions=self.embedding_dims,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = pipeline.chunk_documents(raw_documents) if raw_documents else []
        new_chunk_specs: List[Tuple[int, str, str]] = [
            (idx, compute_chunk_hash(ch.page_content), ch.page_content)
            for idx, ch in enumerate(chunks)
            if ch.page_content and ch.page_content.strip()
        ]
        # Re-normalize sequential chunk_index after filtering blank chunks
        new_chunk_specs = [
            (seq_idx, c_hash, c_text)
            for seq_idx, (_, c_hash, c_text) in enumerate(new_chunk_specs)
        ]

        doc_id = existing_doc["doc_id"] if existing_doc else uuid.uuid4().hex

        existing_by_hash: Dict[str, Deque[Tuple[int, int]]] = defaultdict(deque)
        if existing_doc is not None:
            with self.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT vector_id, chunk_index, chunk_hash
                        FROM document_chunks
                        WHERE doc_id = %s
                        ORDER BY chunk_index ASC, vector_id ASC;
                        """,
                        (doc_id,),
                    )
                    for vec_id, old_idx, old_hash in cur.fetchall():
                        existing_by_hash[old_hash].append((int(vec_id), int(old_idx)))

        reused_count = 0
        reindexed_updates: List[Tuple[int, int]] = []
        chunks_to_embed: List[Tuple[int, str, str]] = []

        for new_idx, c_hash, c_text in new_chunk_specs:
            bucket = existing_by_hash.get(c_hash)
            if bucket:
                vec_id, old_idx = bucket.popleft()
                reused_count += 1
                if old_idx != new_idx:
                    reindexed_updates.append((new_idx, vec_id))
            else:
                chunks_to_embed.append((new_idx, c_hash, c_text))

        deleted_vector_ids: List[int] = [
            vec_id
            for bucket in existing_by_hash.values()
            for vec_id, _ in bucket
        ]

        new_embeddings: Optional[np.ndarray] = None
        if chunks_to_embed:
            from langchain_core.documents import Document

            embed_docs = [Document(page_content=text) for _, _, text in chunks_to_embed]
            new_embeddings = pipeline.embed_chunks(embed_docs)

        with self.pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO documents (doc_id, s3_key, filename, file_hash, size_bytes, status, chunk_count)
                        VALUES (%s, %s, %s, %s, %s, 'indexed', %s)
                        ON CONFLICT (s3_key) DO UPDATE
                        SET filename = EXCLUDED.filename,
                            file_hash = EXCLUDED.file_hash,
                            size_bytes = EXCLUDED.size_bytes,
                            status = 'indexed',
                            chunk_count = EXCLUDED.chunk_count,
                            updated_at = NOW()
                        RETURNING doc_id;
                        """,
                        (doc_id, s3_key, filename, file_hash, size_bytes, len(new_chunk_specs)),
                    )
                    doc_id = cur.fetchone()[0]

                    if deleted_vector_ids:
                        cur.execute(
                            "DELETE FROM document_chunks WHERE doc_id = %s AND vector_id = ANY(%s);",
                            (doc_id, deleted_vector_ids),
                        )

                    if reindexed_updates:
                        cur.executemany(
                            "UPDATE document_chunks SET chunk_index = %s WHERE vector_id = %s;",
                            reindexed_updates,
                        )

                    if chunks_to_embed and new_embeddings is not None:
                        insert_rows = [
                            (
                                doc_id,
                                idx,
                                c_hash,
                                c_text,
                                _format_vector(new_embeddings[pos]),
                            )
                            for pos, (idx, c_hash, c_text) in enumerate(chunks_to_embed)
                        ]
                        cur.executemany(
                            """
                            INSERT INTO document_chunks (doc_id, chunk_index, chunk_hash, content, embedding)
                            VALUES (%s, %s, %s, %s, %s::vector);
                            """,
                            insert_rows,
                        )

        print(
            f"[INFO] [PgVector] Synced '{s3_key}': total={len(new_chunk_specs)}, "
            f"reused={reused_count}, embedded={len(chunks_to_embed)}, deleted={len(deleted_vector_ids)}"
        )
        return {
            "doc_id": doc_id,
            "s3_key": s3_key,
            "skipped": False,
            "total_chunks": len(new_chunk_specs),
            "reused_chunks": reused_count,
            "embedded_chunks": len(chunks_to_embed),
            "deleted_chunks": len(deleted_vector_ids),
        }

    # ------------------------------------------------------------------
    # Compatibility helpers for CLI / legacy scripts
    # ------------------------------------------------------------------

    def build_from_documents(self, documents: List[Any]) -> Dict[str, int]:
        """Group raw LangChain documents by source metadata and sync each file."""
        return self._sync_grouped_documents(documents, clear_missing=True)

    def add_documents(self, documents: List[Any]) -> Dict[str, int]:
        """Incrementally sync raw LangChain documents grouped by source metadata."""
        return self._sync_grouped_documents(documents, clear_missing=False)

    def _sync_grouped_documents(self, documents: List[Any], clear_missing: bool) -> Dict[str, int]:
        if not documents:
            return {"files": 0, "total_chunks": 0, "embedded_chunks": 0, "reused_chunks": 0, "deleted_chunks": 0}

        grouped: Dict[str, List[Any]] = defaultdict(list)
        for doc in documents:
            src = (doc.metadata or {}).get("source") or "inline_document"
            key = Path(str(src)).name
            grouped[key].append(doc)

        totals = {"files": 0, "total_chunks": 0, "embedded_chunks": 0, "reused_chunks": 0, "deleted_chunks": 0}
        if clear_missing:
            self.delete_missing_documents(list(grouped.keys()))

        for key, group_docs in grouped.items():
            combined = "\n".join(d.page_content for d in group_docs)
            file_hash = compute_chunk_hash(combined)
            size_bytes = len(combined.encode("utf-8"))
            stats = self.sync_document_chunks(
                s3_key=key,
                filename=key,
                file_hash=file_hash,
                size_bytes=size_bytes,
                raw_documents=group_docs,
            )
            totals["files"] += 1
            totals["total_chunks"] += stats["total_chunks"]
            totals["embedded_chunks"] += stats["embedded_chunks"]
            totals["reused_chunks"] += stats["reused_chunks"]
            totals["deleted_chunks"] += stats["deleted_chunks"]
        return totals

    # ------------------------------------------------------------------
    # Vector Count, Readiness, and Search
    # ------------------------------------------------------------------

    def count_vectors(self) -> int:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM document_chunks;")
                row = cur.fetchone()
        return int(row[0]) if row else 0

    def is_ready(self) -> bool:
        return self.count_vectors() > 0

    def load(self) -> bool:
        return self.is_ready()

    def reload_if_updated(self) -> bool:
        return False

    def search(self, query_embedding: Union[np.ndarray, Sequence[float]], top_k: int = 5) -> List[dict]:
        if isinstance(query_embedding, np.ndarray):
            vec = query_embedding[0] if query_embedding.ndim > 1 else query_embedding
        else:
            vec = query_embedding

        vec_literal = _format_vector(vec)
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT dc.vector_id, dc.doc_id, d.filename, dc.chunk_index, dc.content,
                           (dc.embedding <-> %s::vector) AS distance
                    FROM document_chunks dc
                    JOIN documents d ON d.doc_id = dc.doc_id
                    ORDER BY dc.embedding <-> %s::vector ASC
                    LIMIT %s;
                    """,
                    (vec_literal, vec_literal, int(top_k)),
                )
                rows = cur.fetchall()

        results: List[dict] = []
        for vector_id, doc_id, filename, chunk_index, content, distance in rows:
            results.append(
                {
                    "index": int(vector_id),
                    "distance": float(distance),
                    "metadata": {
                        "vector_id": int(vector_id),
                        "doc_id": doc_id,
                        "filename": filename,
                        "chunk_index": int(chunk_index),
                        "text": content,
                    },
                }
            )
        return results

    def query(self, query_text: str, top_k: int = 5) -> List[dict]:
        """Embed query_text via SentenceTransformers microservice and run pgvector L2 search."""
        vec = embed_text(query_text)
        return self.search(vec, top_k=top_k)

    def close(self) -> None:
        if self._owns_pool and self.pool is not None:
            try:
                self.pool.close()
            except Exception as e:
                print(f"[WARN] Error closing PgVectorStore pool: {e}")
            finally:
                self.pool = None


# Backwards-compatible alias
FaissVectorStore = PgVectorStore
