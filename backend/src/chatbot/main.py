from chatbot.data_loader import load_all_documents
from chatbot.vectorstore import PgVectorStore
from chatbot.search import RAGSearch

# Example usage
if __name__ == "__main__":
    docs = load_all_documents("data")
    store = PgVectorStore()
    if docs and store.count_vectors() == 0:
        store.build_from_documents(docs)
    rag_search = RAGSearch()
    query = "Explain War with the Marathas?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
