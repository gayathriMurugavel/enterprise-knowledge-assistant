def retrieve_context(db, question: str, top_k: int = 4):
    docs = db.similarity_search(question, k=top_k)
    contexts = [d.page_content for d in docs]
    sources = [d.metadata.get("source", "unknown") for d in docs]
    return contexts, sources
