import hashlib
import json
import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from langchain_core.documents import Document

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_SRC = REPO_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatbot import api
from chatbot.rag_graph import SessionRAGCoordinator
from chatbot.session_store import CheckpointStore
from chatbot.vectorstore import PgVectorStore
from consumer.sqs_consumer import SQSConsumer
from consumer.vectorstore import PgVectorStore as ConsumerPgVectorStore


def _deterministic_vec(text: str, dims: int = 384) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vec = rng.normal(size=dims).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return vec.tolist()


class FakeS3Service:
    def __init__(self):
        self.bucket_name = "test-bucket"
        self.uploaded = []
        self.objects = {}

    def upload_file(self, file_path, object_name=None):
        p = Path(file_path)
        key = object_name or p.name
        self.objects[key] = p.read_bytes()
        self.uploaded.append(key)
        return {"bucket": self.bucket_name, "key": key, "filename": p.name, "size_bytes": len(self.objects[key])}

    def download_file(self, bucket, key, target_path):
        Path(target_path).write_bytes(self.objects[key])

    def list_documents(self):
        return [
            {
                "filename": k,
                "key": k,
                "size_bytes": len(v),
                "extension": Path(k).suffix.lower(),
                "modified_at": 1700000000.0,
                "etag": "mock",
            }
            for k, v in self.objects.items()
        ]


class FakeSQSClient:
    def __init__(self):
        self.deleted_handles = []

    def get_queue_url(self, QueueName):
        return {"QueueUrl": f"https://sqs.mock/{QueueName}"}

    def delete_message(self, QueueUrl, ReceiptHandle):
        self.deleted_handles.append(ReceiptHandle)


class TestPgVectorSyncAndDeduplication(unittest.TestCase):
    DB_URL = "postgresql://user:password@localhost:5432/personaldb"

    def setUp(self):
        self.store = PgVectorStore(database_url=self.DB_URL, embedding_dims=384)
        self.test_keys = []

    def tearDown(self):
        if self.test_keys:
            with self.store.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM documents WHERE s3_key = ANY(%s);", (self.test_keys,))
        self.store.close()

    def test_incremental_chunk_diff_on_small_edit(self):
        key = f"test_incremental_{uuid.uuid4().hex[:8]}.txt"
        self.test_keys.append(key)

        embed_calls = []

        def fake_embed_batch(texts):
            embed_calls.append(list(texts))
            return [_deterministic_vec(t) for t in texts]

        page1 = Document(page_content="Page 1: Mauryan administration under Chandragupta Maurya.")
        page2 = Document(page_content="Page 2: Treaty of Salbai ended the First Anglo-Maratha War in 1782.")
        page3 = Document(page_content="Page 3: Revolt of 1857 began at Meerut on 10 May 1857.")

        with patch("chatbot.embedding._embed_batch_via_service", side_effect=fake_embed_batch), \
             patch("chatbot.embedding._embed_single_via_service", side_effect=_deterministic_vec):
            # Initial sync: all 3 chunks embedded
            stats1 = self.store.sync_document_chunks(
                s3_key=key,
                filename=key,
                file_hash="hash_v1_" + uuid.uuid4().hex[:8],
                size_bytes=200,
                raw_documents=[page1, page2, page3],
            )
            self.assertFalse(stats1["skipped"])
            self.assertEqual(stats1["total_chunks"], 3)
            self.assertEqual(stats1["embedded_chunks"], 3)
            self.assertEqual(stats1["reused_chunks"], 0)
            self.assertEqual(stats1["deleted_chunks"], 0)
            self.assertEqual(len(embed_calls[-1]), 3)

            with self.store.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT chunk_index, vector_id FROM document_chunks WHERE doc_id = %s ORDER BY chunk_index;",
                        (stats1["doc_id"],),
                    )
                    v1_ids = {idx: vid for idx, vid in cur.fetchall()}

            # Small edit: only page 2 changes; page 1 and page 3 stay identical
            page2_edited = Document(
                page_content="Page 2: Treaty of Salbai (May 17, 1782) ended the First Anglo-Maratha War."
            )
            v2_hash = "hash_v2_" + uuid.uuid4().hex[:8]
            stats2 = self.store.sync_document_chunks(
                s3_key=key,
                filename=key,
                file_hash=v2_hash,
                size_bytes=210,
                raw_documents=[page1, page2_edited, page3],
            )
            self.assertFalse(stats2["skipped"])
            self.assertEqual(stats2["total_chunks"], 3)
            self.assertEqual(stats2["reused_chunks"], 2)
            self.assertEqual(stats2["embedded_chunks"], 1)
            self.assertEqual(stats2["deleted_chunks"], 1)
            # Only 1 chunk sent to embedding microservice
            self.assertEqual(len(embed_calls[-1]), 1)
            self.assertIn("May 17, 1782", embed_calls[-1][0])

            with self.store.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT chunk_index, vector_id, content FROM document_chunks WHERE doc_id = %s ORDER BY chunk_index;",
                        (stats1["doc_id"],),
                    )
                    v2_rows = cur.fetchall()

            self.assertEqual(len(v2_rows), 3)
            # Unchanged chunks 0 and 2 kept exact same vector_id; chunk 1 got a new vector_id
            self.assertEqual(v2_rows[0][1], v1_ids[0])
            self.assertEqual(v2_rows[2][1], v1_ids[2])
            self.assertNotEqual(v2_rows[1][1], v1_ids[1])
            self.assertIn("May 17, 1782", v2_rows[1][2])

            # Search confirms pgvector returns updated chunk and does not return stale v1 chunk
            hits = self.store.query("May 17, 1782 Treaty of Salbai", top_k=3)
            hit_texts = [h["metadata"]["text"] for h in hits]
            self.assertTrue(any("May 17, 1782" in t for t in hit_texts))
            self.assertFalse(any("in 1782." in t for t in hit_texts))

    def test_upload_409_duplicate_and_sqs_idempotency(self):
        filename = f"test_dedup_{uuid.uuid4().hex[:8]}.txt"
        self.test_keys.append(filename)
        content_v1 = b"Unique historical study notes about the Battle of Plassey 1757."

        fake_s3 = FakeS3Service()
        fake_sqs = FakeSQSClient()
        ckpt_store = CheckpointStore(backend="memory")
        rag = SimpleNamespace(
            vectorstore=self.store,
            llm=SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content="ok")),
        )

        api.state["rag"] = rag
        api.state["store"] = ckpt_store
        api.state["coordinator"] = SessionRAGCoordinator(
            rag_provider=lambda: rag,
            store=ckpt_store,
            system_prompt="test",
        )

        consumer_store = ConsumerPgVectorStore(database_url=self.DB_URL, embedding_dims=384)
        try:
            with patch("chatbot.api.get_s3_service", return_value=fake_s3), \
                 patch("consumer.embedding._embed_batch_via_service", side_effect=lambda texts: [_deterministic_vec(t) for t in texts]):
                client = TestClient(api.app)

                # 1. First upload succeeds (200) and registers pending in Postgres
                res1 = client.post(
                    "/upload",
                    files={"file": (filename, content_v1, "text/plain")},
                )
                self.assertEqual(res1.status_code, 200)
                body1 = res1.json()
                self.assertFalse(body1["is_update"])
                self.assertEqual(len(fake_s3.uploaded), 1)

                # 2. Exact duplicate upload is rejected with 409 Conflict before S3 upload
                res_dup = client.post(
                    "/upload",
                    files={"file": (f"renamed_{filename}", content_v1, "text/plain")},
                )
                self.assertEqual(res_dup.status_code, 409)
                self.assertIn("already exists", res_dup.json()["detail"])
                self.assertEqual(len(fake_s3.uploaded), 1)

                # 3. SQSConsumer processes the file from S3 -> indexes into pgvector
                consumer = SQSConsumer(
                    queue_url="https://sqs.mock/file-vector-queue",
                    vectorstore=consumer_store,
                    database_url=self.DB_URL,
                )
                consumer.sqs = fake_sqs
                consumer.s3 = fake_s3

                sqs_msg = {
                    "ReceiptHandle": "rh-1",
                    "Body": json.dumps({"bucket": "test-bucket", "key": filename}),
                }
                self.assertTrue(consumer.process_message(sqs_msg))
                doc_row = self.store.get_document_by_key(filename)
                self.assertEqual(doc_row["status"], "indexed")
                self.assertEqual(doc_row["chunk_count"], 1)

                # 4. Duplicate SQS delivery is skipped idempotently without re-embedding
                with patch("consumer.embedding._embed_batch_via_service", side_effect=AssertionError("Should not re-embed!")):
                    sqs_msg_dup = {
                        "ReceiptHandle": "rh-2",
                        "Body": json.dumps({"bucket": "test-bucket", "key": filename}),
                    }
                    self.assertTrue(consumer.process_message(sqs_msg_dup))
                    self.assertEqual(fake_sqs.deleted_handles, ["rh-1", "rh-2"])

                # 5. Another 409 check now that status == 'indexed'
                res_dup2 = client.post(
                    "/upload",
                    files={"file": (filename, content_v1, "text/plain")},
                )
                self.assertEqual(res_dup2.status_code, 409)
        finally:
            consumer_store.close()
            ckpt_store.close()
            api.state.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
