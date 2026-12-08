import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_aws import ChatBedrock
from psycopg_pool import ConnectionPool

from chatbot.vectorstore import PgVectorStore, compute_file_hash

# Load backend environment variables
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
load_dotenv()


class RAGSearch:
    """
    RAG search using:
      - Standalone SentenceTransformers microservice (all-MiniLM-L6-v2, 384 dims) for vector embeddings
      - PostgreSQL + pgvector for document registry, chunk hashes, and vector search
      - Amazon Bedrock Nova Lite for LLM response generation ONLY
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        embedding_dims: Optional[int] = None,
        llm_model: Optional[str] = None,
        database_url: Optional[str] = None,
        pool: Optional[ConnectionPool] = None,
    ):
        resolved_dir = persist_dir or os.getenv("FAISS_PERSIST_DIR", "pgvector")
        emb_dims = embedding_dims or int(os.getenv("EMBEDDING_DIMS", "384"))
        region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION", "ap-southeast-2")

        self.vectorstore = PgVectorStore(
            persist_dir=resolved_dir,
            embedding_dims=emb_dims,
            database_url=database_url,
            pool=pool,
        )

        # Optionally sync/build vector store on startup if empty
        build_on_startup = os.getenv("BUILD_INDEX_ON_STARTUP", "true").lower() == "true"
        current_count = self.vectorstore.count_vectors()
        if current_count == 0:
            if build_on_startup:
                try:
                    from chatbot.data_loader import load_file
                    from chatbot.s3_service import get_s3_service

                    s3 = get_s3_service()
                    project_root = Path(__file__).resolve().parent.parent.parent
                    data_dir = project_root / "data"
                    synced_files = s3.sync_s3_to_local(data_dir)
                    if synced_files:
                        for fp in synced_files:
                            docs = load_file(fp)
                            self.vectorstore.sync_document_chunks(
                                s3_key=fp.name,
                                filename=fp.name,
                                file_hash=compute_file_hash(fp),
                                size_bytes=fp.stat().st_size,
                                raw_documents=docs,
                            )
                    else:
                        from chatbot.data_loader import load_all_documents

                        docs = load_all_documents("data")
                        if docs:
                            self.vectorstore.build_from_documents(docs)
                except Exception as e:
                    print(f"[WARN] Failed to build pgvector store from S3/local at startup: {e}")
            else:
                print("[WARN] PgVectorStore is empty; skipping startup build (BUILD_INDEX_ON_STARTUP=false).")
        else:
            print(f"[INFO] PgVectorStore ready with {current_count} vector(s).")

        # Bedrock LLM — used solely for text response generation
        model_id = llm_model or os.getenv("BEDROCK_LLM_MODEL", "amazon.nova-lite-v1:0")
        self.llm = ChatBedrock(
            model_id=model_id,
            region_name=region,
            model_kwargs={"temperature": 0.2, "max_tokens": 1024},
        )
        print(f"[INFO] Bedrock LLM initialized for text generation: {model_id} (region={region})")

    def search_and_summarize(self, query: str, top_k: int = 5) -> str:
        results = self.vectorstore.query(query, top_k=top_k)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = (
            f"Summarize the following context for the query: '{query}'\n\n"
            f"Context:\n{context}\n\nSummary:"
        )
        response = self.llm.invoke([prompt])
        return response.content


if __name__ == "__main__":
    rag = RAGSearch()
    summary = rag.search_and_summarize("What is attention mechanism?", top_k=3)
    print("Summary:", summary)
