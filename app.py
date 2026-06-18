import os
import streamlit as st
from dotenv import load_dotenv

from src.config import CONFIG
from src.rag.loader import load_documents
from src.rag.chunker import chunk_documents
from src.rag.vector_store import build_vector_store, load_vector_store
from src.rag.retriever import retrieve_context
from src.mcp.mcp_client import get_filesystem_snapshot
from src.crew.crew_builder import run_crew
from src.eval.ragas_eval import evaluate_with_ragas


load_dotenv()

st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide")
st.title("Enterprise Knowledge Assistant")
st.caption("CrewAI + RAG + RAGAS + MCP")


@st.cache_resource
def get_db():
    return load_vector_store(CONFIG.chroma_dir, CONFIG.collection_name)


with st.sidebar:
    st.header("Setup")
    if st.button("Ingest Knowledge Base"):
        docs = load_documents(CONFIG.knowledge_dir)
        chunks = chunk_documents(docs)
        build_vector_store(chunks, CONFIG.chroma_dir, CONFIG.collection_name)
        st.success(f"Ingested {len(docs)} docs into {len(chunks)} chunks")

    st.markdown("MCP Root")
    st.code(CONFIG.mcp_root)

question = st.text_input("Ask a question", "What is the policy for VPN access and incident escalation?")

if st.button("Run Assistant"):
    db = get_db()
    contexts, sources = retrieve_context(db, question, top_k=CONFIG.top_k)

    mcp_snapshot = get_filesystem_snapshot(CONFIG.mcp_root)
    mcp_text = str(mcp_snapshot)

    context_text = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])

    with st.spinner("Running CrewAI agents..."):
        crew_result = run_crew(
            model=CONFIG.model,
            question=question,
            context=context_text,
            mcp_context=mcp_text,
        )

    final_answer = str(crew_result)

    st.subheader("Final Answer")
    st.write(final_answer)

    st.subheader("Retrieved Context")
    for i, (ctx, src) in enumerate(zip(contexts, sources), start=1):
        with st.expander(f"Chunk {i} from {src}"):
            st.write(ctx)

    st.subheader("MCP Interaction")
    st.json(mcp_snapshot)

    st.subheader("RAGAS Evaluation")
    ragas_df, interpretation = evaluate_with_ragas(
        question=question,
        answer=final_answer,
        contexts=contexts,
        ground_truth="",
    )
    st.dataframe(ragas_df)

    st.subheader("Interpretation")
    for item in interpretation:
        st.write(f"- {item}")

    os.makedirs("outputs", exist_ok=True)
    ragas_df.to_csv("outputs/ragas_scores.csv", index=False)
    with open("outputs/final_answer.txt", "w", encoding="utf-8") as f:
        f.write(final_answer)
