import sys
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

# Ensure backend/src is on sys.path
BACKEND_SRC = Path(__file__).resolve().parent.parent / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from fastapi.testclient import TestClient

from chatbot import api
from chatbot.rag_graph import SessionRAGCoordinator
from chatbot.session_store import CheckpointStore


class FakeVectorStore:
    def __init__(self):
        self.index = object()
        self.metadata = [{"text": "Treaty of Salbai (1782) ended the First Anglo-Maratha War."}]
        self.queries = []

    def count_vectors(self):
        return len(self.metadata)

    def is_ready(self):
        return len(self.metadata) > 0

    def reload_if_updated(self):
        return False

    def query(self, query_text: str, top_k: int = 4):
        self.queries.append(query_text)
        return [
            {
                "index": 0,
                "distance": 0.1234,
                "metadata": {
                    "text": (
                        "The First Anglo-Maratha War (1775-1782) ended with the Treaty of Salbai. "
                        "The Second Anglo-Maratha War (1803-1805) involved the Treaty of Bassein."
                    )
                },
            }
        ]


class FakeLLM:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        last_text = str(messages[-1][1]) if messages else ""
        if "Standalone search query:" in last_text:
            return SimpleNamespace(content="Treaties of the Anglo-Maratha Wars")
        if "Updated concise summary:" in last_text:
            return SimpleNamespace(content="Discussed Anglo-Maratha Wars and key treaties (Salbai, Bassein).")
        return SimpleNamespace(content=f"Mock answer for: {last_text.splitlines()[-1]}")


class FakeRAG:
    def __init__(self):
        self.vectorstore = FakeVectorStore()
        self.llm = FakeLLM()


class TestSessionCheckpoints(unittest.TestCase):
    def _exercise_coordinator(self, store: CheckpointStore):
        rag = FakeRAG()
        coord = SessionRAGCoordinator(
            rag_provider=lambda: rag,
            store=store,
            system_prompt="You are a test tutor.",
            max_history_turns=2,
        )

        # Turn 1: creates session automatically
        res1 = coord.run_turn(session_id=None, message="Explain the Anglo-Maratha wars")
        sid = res1["session_id"]
        ckpt1 = res1["checkpoint_id"]
        self.assertTrue(sid)
        self.assertTrue(ckpt1)
        self.assertEqual(res1["standalone_query"], "Explain the Anglo-Maratha wars")

        try:
            # Turn 2: follow-up should trigger query contextualization from checkpointed history
            res2 = coord.run_turn(session_id=sid, message="What were its key treaties?")
            ckpt2 = res2["checkpoint_id"]
            self.assertNotEqual(ckpt1, ckpt2)
            self.assertEqual(res2["standalone_query"], "Treaties of the Anglo-Maratha Wars")
            self.assertEqual(rag.vectorstore.queries[-1], "Treaties of the Anglo-Maratha Wars")

            # Turn 3: exceeds max_history_turns=2, triggers rolling summary coordination
            res3 = coord.run_turn(session_id=sid, message="Who signed the Treaty of Bassein?")
            ckpt3 = res3["checkpoint_id"]
            self.assertNotEqual(ckpt2, ckpt3)

            state_after_3 = coord.get_session_state(sid)
            self.assertEqual(len(state_after_3["messages"]), 6)
            self.assertIn("Anglo-Maratha Wars", state_after_3["summary"])

            # Checkpoints list should contain 3 completed turns (newest first)
            ckpts = coord.list_checkpoints(sid)
            self.assertEqual(len(ckpts), 3)
            self.assertTrue(ckpts[0]["is_current"])
            self.assertEqual(ckpts[0]["turn_number"], 3)
            self.assertEqual(ckpts[2]["turn_number"], 1)

            # Fork from checkpoint 1 into an independent branch
            forked = coord.fork_checkpoint(session_id=sid, checkpoint_id=ckpt1, title="Branch Test")
            fork_sid = forked["session"]["session_id"]
            try:
                self.assertNotEqual(fork_sid, sid)
                self.assertEqual(len(forked["messages"]), 2)
                fork_state = coord.get_session_state(fork_sid)
                self.assertEqual(len(fork_state["messages"]), 2)
            finally:
                store.delete_session(fork_sid)

            # Restore original session back to checkpoint 1
            restored = coord.restore_checkpoint(session_id=sid, checkpoint_id=ckpt1)
            self.assertEqual(restored["restored_from"], ckpt1)
            self.assertEqual(len(restored["messages"]), 2)

            state_restored = coord.get_session_state(sid)
            self.assertEqual(len(state_restored["messages"]), 2)

            # Subsequent turn continues cleanly from restored history
            res4 = coord.run_turn(session_id=sid, message="Summarize the First war")
            self.assertEqual(len(coord.get_session_state(sid)["messages"]), 4)
            self.assertTrue(res4["checkpoint_id"])
        finally:
            self.assertTrue(store.delete_session(sid))
            self.assertIsNone(store.get_session(sid))

    def test_memory_checkpointer_flow(self):
        store = CheckpointStore(backend="memory")
        try:
            self._exercise_coordinator(store)
        finally:
            store.close()

    def test_postgres_checkpointer_flow(self):
        store = CheckpointStore(
            backend="postgres",
            database_url="postgresql://user:password@localhost:5432/personaldb",
        )
        try:
            self.assertTrue(store.is_healthy())
            self._exercise_coordinator(store)
        finally:
            store.close()

    def test_fastapi_endpoints_with_postgres(self):
        fake_rag = FakeRAG()
        store = CheckpointStore(
            backend="postgres",
            database_url="postgresql://user:password@localhost:5432/personaldb",
        )
        coord = SessionRAGCoordinator(
            rag_provider=lambda: fake_rag,
            store=store,
            system_prompt="You are a test tutor.",
            max_history_turns=6,
        )

        # Inject test dependencies without triggering real Bedrock/S3 startup
        api.state["rag"] = fake_rag
        api.state["store"] = store
        api.state["coordinator"] = coord

        created_ids = []
        try:
            client = TestClient(api.app)

            health_res = client.get("/health")
            self.assertEqual(health_res.status_code, 200)
            health = health_res.json()
            self.assertTrue(health["db_connected"])
            self.assertEqual(health["checkpoint_backend"], "postgres")

            # Create session explicitly
            s_res = client.post("/sessions", json={"title": f"Test Session {uuid.uuid4().hex[:6]}"})
            self.assertEqual(s_res.status_code, 200)
            sid = s_res.json()["session"]["session_id"]
            created_ids.append(sid)

            # Chat turn 1 & 2
            c1 = client.post("/chat", json={"session_id": sid, "message": "Explain Mauryan Empire"})
            self.assertEqual(c1.status_code, 200)
            ckpt1 = c1.json()["checkpoint_id"]

            c2 = client.post("/chat", json={"session_id": sid, "message": "What was its capital?"})
            self.assertEqual(c2.status_code, 200)
            self.assertEqual(c2.json()["standalone_query"], "Treaties of the Anglo-Maratha Wars")

            # List checkpoints
            cp_res = client.get(f"/sessions/{sid}/checkpoints")
            self.assertEqual(cp_res.status_code, 200)
            self.assertEqual(len(cp_res.json()["checkpoints"]), 2)

            # Rename session
            ren_res = client.patch(f"/sessions/{sid}", json={"title": "Renamed History Session"})
            self.assertEqual(ren_res.status_code, 200)
            self.assertEqual(ren_res.json()["session"]["title"], "Renamed History Session")

            # Fork from checkpoint 1
            fork_res = client.post(f"/sessions/{sid}/checkpoints/{ckpt1}/fork", json={})
            self.assertEqual(fork_res.status_code, 200)
            fork_sid = fork_res.json()["session"]["session_id"]
            created_ids.append(fork_sid)
            self.assertEqual(len(fork_res.json()["messages"]), 2)

            # Restore original session to checkpoint 1
            rest_res = client.post(f"/sessions/{sid}/checkpoints/{ckpt1}/restore")
            self.assertEqual(rest_res.status_code, 200)
            self.assertEqual(len(rest_res.json()["messages"]), 2)

            # Get session state
            get_res = client.get(f"/sessions/{sid}")
            self.assertEqual(get_res.status_code, 200)
            self.assertEqual(len(get_res.json()["messages"]), 2)
        finally:
            for sid in created_ids:
                store.delete_session(sid)
            store.close()
            api.state.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
