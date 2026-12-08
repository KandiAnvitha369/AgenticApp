import uuid
from typing import Any, Callable, Dict, List, Optional
from typing_extensions import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages

from chatbot.session_store import CheckpointStore, DEFAULT_SESSION_TITLE


class RagSessionState(TypedDict, total=False):
    """State persisted across turns by LangGraph checkpoints."""

    messages: Annotated[List[AnyMessage], add_messages]
    summary: str
    summarized_count: int
    current_question: str
    standalone_query: str
    top_k: int
    retrieved_sources: List[Dict[str, Any]]
    answer: str
    has_hits: bool


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content) if content is not None else ""


def _clone_messages(messages: List[AnyMessage]) -> List[AnyMessage]:
    cloned: List[AnyMessage] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            cloned.append(
                HumanMessage(
                    id=uuid.uuid4().hex,
                    content=msg.content,
                    additional_kwargs=dict(msg.additional_kwargs or {}),
                )
            )
        elif isinstance(msg, AIMessage):
            cloned.append(
                AIMessage(
                    id=uuid.uuid4().hex,
                    content=msg.content,
                    additional_kwargs=dict(msg.additional_kwargs or {}),
                )
            )
    return cloned


def serialize_messages(messages: List[AnyMessage]) -> List[Dict[str, Any]]:
    """Convert LangChain messages stored in a checkpoint into API response dicts."""
    serialized: List[Dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            serialized.append(
                {
                    "role": "user",
                    "content": _extract_text(msg.content),
                    "sources": [],
                    "standalone_query": None,
                }
            )
        elif isinstance(msg, AIMessage):
            kwargs = msg.additional_kwargs or {}
            serialized.append(
                {
                    "role": "assistant",
                    "content": _extract_text(msg.content),
                    "sources": kwargs.get("sources", []),
                    "standalone_query": kwargs.get("standalone_query"),
                }
            )
    return serialized


class SessionRAGCoordinator:
    """
    Coordinates multi-turn RAG sessions using a LangGraph StateGraph backed by
    a persistent PostgreSQL checkpointer (`CheckpointStore`).
    """

    def __init__(
        self,
        rag_provider: Callable[[], Any],
        store: CheckpointStore,
        system_prompt: str,
        max_history_turns: int = 6,
    ):
        self.rag_provider = rag_provider
        self.store = store
        self.system_prompt = system_prompt
        self.max_history_turns = max_history_turns
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(RagSessionState)
        builder.add_node("coordinate_history", self._coordinate_history_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("generate", self._generate_node)

        builder.add_edge(START, "coordinate_history")
        builder.add_edge("coordinate_history", "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", END)

        return builder.compile(checkpointer=self.store.checkpointer)

    def _coordinate_history_node(self, state: RagSessionState) -> Dict[str, Any]:
        """
        Coordinate conversation history before retrieval:
        1. Maintain a rolling summary when messages exceed the active window.
        2. Contextualize follow-up questions into standalone retrieval queries.
        """
        prior = state.get("messages") or []
        summary = state.get("summary") or ""
        summarized_count = int(state.get("summarized_count") or 0)
        question = (state.get("current_question") or "").strip()

        rag = self.rag_provider()

        # 1. Condense older turns beyond the active sliding window
        overflow_end = len(prior) - self.max_history_turns
        if overflow_end > summarized_count and (overflow_end - summarized_count) >= 2 and rag is not None:
            older_slice = prior[summarized_count:overflow_end]
            transcript = "\n".join(
                f"{'Student' if isinstance(m, HumanMessage) else 'Tutor'}: {_extract_text(m.content)}"
                for m in older_slice
            )
            summary_prompt = (
                "Condense the following tutoring conversation history into a brief factual summary "
                "preserving key historical names, dates, treaties, events, and topics discussed.\n\n"
                f"Existing summary:\n{summary or '(none)'}\n\n"
                f"New turns to incorporate:\n{transcript}\n\n"
                "Updated concise summary:"
            )
            try:
                res = rag.llm.invoke([("human", summary_prompt)])
                new_summary = _extract_text(res.content).strip()
                if new_summary:
                    summary = new_summary
                    summarized_count = overflow_end
            except Exception as e:
                print(f"[WARN] History summarization skipped: {e}")

        # 2. Contextualize follow-up question for vector retrieval
        standalone_query = question
        if (prior or summary) and rag is not None and question:
            recent = prior[-self.max_history_turns :]
            recent_text = "\n".join(
                f"{'Student' if isinstance(m, HumanMessage) else 'Tutor'}: {_extract_text(m.content)}"
                for m in recent
            )
            rewrite_prompt = (
                "Given the conversation context below, rewrite the latest student question as a "
                "standalone search query for a History textbook knowledge base. "
                "Resolve pronouns or implicit references (like 'it', 'they', 'those treaties'). "
                "If the question is already standalone, return it unchanged. "
                "Return ONLY the search query text with no quotes or explanation.\n\n"
                f"Earlier summary: {summary or '(none)'}\n"
                f"Recent conversation:\n{recent_text or '(none)'}\n\n"
                f"Latest question: {question}\n"
                "Standalone search query:"
            )
            try:
                res = rag.llm.invoke([("human", rewrite_prompt)])
                rewritten = _extract_text(res.content).strip().strip('"').strip("'")
                if rewritten:
                    standalone_query = rewritten
            except Exception as e:
                print(f"[WARN] Query contextualization fallback to raw question: {e}")

        return {
            "summary": summary,
            "summarized_count": summarized_count,
            "standalone_query": standalone_query,
        }

    def _retrieve_node(self, state: RagSessionState) -> Dict[str, Any]:
        rag = self.rag_provider()
        query = state.get("standalone_query") or state.get("current_question") or ""
        top_k = int(state.get("top_k") or 4)

        results = rag.vectorstore.query(query, top_k=top_k)
        hits = [r for r in results if r.get("metadata") and r["metadata"].get("text")]
        sources = [
            {
                "text": str(h["metadata"]["text"]),
                "distance": float(h["distance"]),
            }
            for h in hits
        ]
        return {
            "retrieved_sources": sources,
            "has_hits": len(sources) > 0,
        }

    def _generate_node(self, state: RagSessionState) -> Dict[str, Any]:
        question = state.get("current_question") or ""
        standalone_query = state.get("standalone_query") or question
        prior = state.get("messages") or []
        summary = state.get("summary") or ""
        retrieved = state.get("retrieved_sources") or []

        if not state.get("has_hits"):
            answer = "I couldn't find anything relevant in the study material."
            sources_to_save: List[Dict[str, Any]] = []
        else:
            rag = self.rag_provider()
            context = "\n\n---\n\n".join(s["text"] for s in retrieved)

            system_content = self.system_prompt
            if summary:
                system_content = f"{system_content}\n\nEarlier conversation summary:\n{summary}"

            llm_messages: List[tuple] = [("system", system_content)]
            for m in prior[-self.max_history_turns :]:
                role = "human" if isinstance(m, HumanMessage) else "ai"
                llm_messages.append((role, _extract_text(m.content)))
            llm_messages.append(("human", f"Context:\n{context}\n\nQuestion: {question}"))

            response = rag.llm.invoke(llm_messages)
            answer = _extract_text(response.content)
            sources_to_save = [
                {"text": s["text"][:400], "distance": float(s["distance"])}
                for s in retrieved
            ]

        new_messages: List[AnyMessage] = [
            HumanMessage(id=uuid.uuid4().hex, content=question),
            AIMessage(
                id=uuid.uuid4().hex,
                content=answer,
                additional_kwargs={
                    "sources": sources_to_save,
                    "standalone_query": standalone_query,
                },
            ),
        ]
        return {
            "messages": new_messages,
            "answer": answer,
            "retrieved_sources": sources_to_save,
        }

    def run_turn(
        self,
        session_id: Optional[str],
        message: str,
        top_k: int = 4,
        checkpoint_id: Optional[str] = None,
        seed_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Execute one checkpointed RAG turn for a session."""
        session = self.store.ensure_session(session_id=session_id)
        sid = session["session_id"]

        head_config: Dict[str, Any] = {"configurable": {"thread_id": sid}}
        current_snapshot = self.graph.get_state(head_config)
        existing_messages = (current_snapshot.values or {}).get("messages") or []

        # Backwards-compatible history seeding for stateless callers
        if not existing_messages and seed_history:
            seeded: List[AnyMessage] = []
            for item in seed_history:
                role = item.get("role")
                content = item.get("content", "")
                if role == "user":
                    seeded.append(HumanMessage(id=uuid.uuid4().hex, content=content))
                elif role == "assistant":
                    seeded.append(AIMessage(id=uuid.uuid4().hex, content=content))
            if seeded:
                self.graph.update_state(head_config, {"messages": seeded}, as_node="generate")

        invoke_config: Dict[str, Any] = {"configurable": {"thread_id": sid}}
        if checkpoint_id:
            invoke_config["configurable"]["checkpoint_id"] = checkpoint_id

        result = self.graph.invoke(
            {
                "current_question": message,
                "top_k": top_k,
            },
            config=invoke_config,
        )

        latest_snapshot = self.graph.get_state(head_config)
        latest_checkpoint_id = latest_snapshot.config["configurable"].get("checkpoint_id")
        all_messages = (latest_snapshot.values or {}).get("messages") or []

        # Auto-title new sessions from the first user prompt
        new_title: Optional[str] = None
        if session.get("title") == DEFAULT_SESSION_TITLE:
            clean = " ".join(message.strip().split())
            new_title = clean[:56] + ("..." if len(clean) > 56 else "")

        self.store.update_session(
            session_id=sid,
            title=new_title,
            message_count=len(all_messages),
            last_checkpoint_id=latest_checkpoint_id,
        )

        return {
            "session_id": sid,
            "checkpoint_id": latest_checkpoint_id,
            "standalone_query": result.get("standalone_query"),
            "answer": result.get("answer", ""),
            "sources": result.get("retrieved_sources", []),
        }

    def get_session_state(self, session_id: str) -> Dict[str, Any]:
        """Return the current checkpointed messages and summary for a session."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": session_id}})
        values = snapshot.values or {}
        messages = values.get("messages") or []
        checkpoint_id = snapshot.config["configurable"].get("checkpoint_id") if snapshot.config else None
        return {
            "messages": serialize_messages(messages),
            "summary": values.get("summary") or "",
            "checkpoint_id": checkpoint_id,
        }

    def list_checkpoints(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """List turn-level checkpoints for a session (newest first)."""
        config = {"configurable": {"thread_id": session_id}}
        snapshots = list(self.graph.get_state_history(config))

        turn_snapshots = []
        for snap in snapshots:
            # Keep completed states (either normal turn completion or update/restore)
            if snap.next:
                continue
            vals = snap.values or {}
            msgs = vals.get("messages") or []
            if not msgs:
                continue
            turn_snapshots.append(snap)

        total = len(turn_snapshots)
        checkpoints: List[Dict[str, Any]] = []
        for idx, snap in enumerate(turn_snapshots[:limit]):
            vals = snap.values or {}
            msgs = vals.get("messages") or []
            meta = snap.metadata or {}

            last_human = next((m for m in reversed(msgs) if isinstance(m, HumanMessage)), None)
            last_ai = next((m for m in reversed(msgs) if isinstance(m, AIMessage)), None)
            user_msg = vals.get("current_question") or (_extract_text(last_human.content) if last_human else "")
            answer_text = vals.get("answer") or (_extract_text(last_ai.content) if last_ai else "")
            preview = answer_text.strip().replace("\n", " ")
            if len(preview) > 120:
                preview = preview[:117] + "..."

            parent_id = None
            if snap.parent_config and "configurable" in snap.parent_config:
                parent_id = snap.parent_config["configurable"].get("checkpoint_id")

            checkpoints.append(
                {
                    "checkpoint_id": snap.config["configurable"].get("checkpoint_id"),
                    "parent_checkpoint_id": parent_id,
                    "turn_number": total - idx,
                    "step": meta.get("step"),
                    "source": meta.get("source"),
                    "created_at": snap.created_at,
                    "user_message": user_msg,
                    "standalone_query": vals.get("standalone_query"),
                    "answer_preview": preview,
                    "message_count": len(msgs),
                    "is_restored": meta.get("source") == "update",
                    "is_current": idx == 0,
                }
            )
        return checkpoints

    def restore_checkpoint(self, session_id: str, checkpoint_id: str) -> Dict[str, Any]:
        """Rewind a session's active state to the specified historical checkpoint."""
        target = self.graph.get_state(
            {"configurable": {"thread_id": session_id, "checkpoint_id": checkpoint_id}}
        )
        values = target.values or {}
        target_messages = values.get("messages") or []
        if not target.config or not values:
            raise KeyError(f"Checkpoint '{checkpoint_id}' not found for session '{session_id}'.")

        cloned = _clone_messages(target_messages)
        update_payload = {
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *cloned],
            "summary": values.get("summary") or "",
            "summarized_count": int(values.get("summarized_count") or 0),
            "current_question": values.get("current_question") or "",
            "standalone_query": values.get("standalone_query") or "",
            "retrieved_sources": values.get("retrieved_sources") or [],
            "answer": values.get("answer") or "",
            "has_hits": bool(values.get("has_hits", True)),
        }

        head_config = {"configurable": {"thread_id": session_id}}
        new_config = self.graph.update_state(head_config, update_payload, as_node="generate")
        new_checkpoint_id = new_config["configurable"].get("checkpoint_id")

        self.store.update_session(
            session_id=session_id,
            message_count=len(cloned),
            last_checkpoint_id=new_checkpoint_id,
        )

        return {
            "session_id": session_id,
            "checkpoint_id": new_checkpoint_id,
            "restored_from": checkpoint_id,
            "messages": serialize_messages(cloned),
            "summary": update_payload["summary"],
        }

    def fork_checkpoint(
        self,
        session_id: str,
        checkpoint_id: str,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Branch a new independent session starting from a historical checkpoint."""
        src_session = self.store.get_session(session_id)
        if src_session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        target = self.graph.get_state(
            {"configurable": {"thread_id": session_id, "checkpoint_id": checkpoint_id}}
        )
        values = target.values or {}
        if not target.config or not values:
            raise KeyError(f"Checkpoint '{checkpoint_id}' not found for session '{session_id}'.")

        branch_title = (title or "").strip() or f"{src_session['title']} (Branch)"
        new_session = self.store.create_session(title=branch_title)
        new_sid = new_session["session_id"]

        cloned = _clone_messages(values.get("messages") or [])
        update_payload = {
            "messages": cloned,
            "summary": values.get("summary") or "",
            "summarized_count": int(values.get("summarized_count") or 0),
            "current_question": values.get("current_question") or "",
            "standalone_query": values.get("standalone_query") or "",
            "retrieved_sources": values.get("retrieved_sources") or [],
            "answer": values.get("answer") or "",
            "has_hits": bool(values.get("has_hits", True)),
        }

        new_config = self.graph.update_state(
            {"configurable": {"thread_id": new_sid}},
            update_payload,
            as_node="generate",
        )
        new_checkpoint_id = new_config["configurable"].get("checkpoint_id")

        updated_session = self.store.update_session(
            session_id=new_sid,
            message_count=len(cloned),
            last_checkpoint_id=new_checkpoint_id,
        )

        return {
            "session": updated_session or new_session,
            "messages": serialize_messages(cloned),
            "summary": update_payload["summary"],
            "forked_from_session_id": session_id,
            "forked_from_checkpoint_id": checkpoint_id,
        }
