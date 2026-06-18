# Enterprise Knowledge Assistant using CrewAI, RAGAS, and MCP

## 1. Project Overview
This project solves enterprise knowledge fragmentation by combining retrieval-augmented generation with agentic orchestration and quality evaluation.

### Business Problem
Enterprise information is spread across policy documents, knowledge files, and operational notes, making accurate retrieval slow and inconsistent.

### Solution Approach
- CrewAI orchestrates three agents: Research, Response Generation, and Evaluation.
- RAG pipeline retrieves grounded context from enterprise documents.
- MCP integration pulls live filesystem context through Filesystem MCP Server.
- RAGAS evaluates answer quality across four mandatory metrics.

## 2. Architecture

### High-level Components
- UI: Streamlit
- Multi-agent orchestration: CrewAI
- Retrieval: LangChain + Chroma + SentenceTransformers
- Evaluation: RAGAS
- External system integration: MCP Filesystem Server

### Architecture Diagram
```mermaid
flowchart LR
		U[User] --> UI[Streamlit App]

		UI --> ING[Ingestion Pipeline]
		ING --> L[Document Loader]
		L --> C[Chunker]
		C --> E[Embedding Model]
		E --> V[(Chroma Vector DB)]

		UI --> Q[User Question]
		Q --> R[Retriever Top-K]
		V --> R

		R --> CTX[Retrieved Context]
		UI --> MCP[MCP Filesystem Server]
		MCP --> MCTX[MCP Context Snapshot]

		CTX --> CR[CrewAI Agents]
		MCTX --> CR
		Q --> CR

		subgraph Crew
			A1[Research Agent]
			A2[Response Generation Agent]
			A3[Evaluation Agent]
			A1 --> A2 --> A3
		end

		CR --> A1
		A2 --> ANS[Final Answer]
		ANS --> RG[RAGAS Evaluation]
		RG --> OUT[Scores and Interpretation]
		OUT --> UI
```

### Agent Workflow
1. Research Agent receives question, retrieved chunks, and MCP evidence.
2. Response Generation Agent produces grounded final response.
3. Evaluation Agent reviews quality and risks.
4. RAGAS scores are computed and displayed.

### Agent Workflow Diagram
```mermaid
flowchart TD
	S[Start Request] --> Q[Capture User Question]
	Q --> RET[Retrieve Top-K Context]
	Q --> MCPQ[Fetch MCP Filesystem Snapshot]

	RET --> RA[Research Agent]
	MCPQ --> RA
	Q --> RA

	RA --> RB[Evidence Brief]
	RB --> GA[Response Generation Agent]
	Q --> GA

	GA --> FA[Final Answer]
	FA --> EA[Evaluation Agent]
	RET --> EA

	EA --> RAG[RAGAS Metrics]
	RAG --> F[Faithfulness]
	RAG --> AR[Answer Relevancy]
	RAG --> CP[Context Precision]
	RAG --> CR[Context Recall]

	F --> END[Display Answer, Metrics, Interpretation]
	AR --> END
	CP --> END
	CR --> END
```

## 3. Setup Instructions

### Prerequisites
- Python 3.10+
- Node.js (for MCP filesystem server via npx)
- Ollama installed and running locally
- An Ollama chat model pulled locally (example: phi4-mini:latest)

### Install
1. Create a virtual environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Configure
Set environment variables as needed:
- MODEL (default: ollama/phi4-mini:latest)
- OLLAMA_BASE_URL (default: http://localhost:11434)
- OLLAMA_API_KEY (default: ollama)
- KNOWLEDGE_DIR (default: data/knowledge)
- CHROMA_DIR (default: .chroma)
- CHROMA_COLLECTION (default: enterprise_knowledge)
- TOP_K (default: 4)
- MCP_ROOT (default: data/knowledge)

Start Ollama and pull a model before running the app:

```bash
ollama serve
ollama pull phi4-mini:latest
```

## 4. Execution Steps

1. Start application:

```bash
streamlit run app.py
```

2. Click Ingest Knowledge Base.
3. Ask a question and click Run Assistant.
4. Capture screenshots for:
- app startup
- crew execution result
- retrieved chunks
- MCP interaction panel
- RAGAS scores
- final answer

## 5. RAG Design
- Document source: files under data/knowledge
- Chunking: RecursiveCharacterTextSplitter (size 800, overlap 120)
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Vector DB: Chroma

## 6. CrewAI Design
### Agents
- Research Agent: context analysis and evidence extraction
- Response Generation Agent: grounded answer generation
- Evaluation Agent: quality review and improvement suggestion

### Task Flow
Sequential Crew process with three tasks mapped to the three agents.

## 7. MCP Integration
- MCP server: @modelcontextprotocol/server-filesystem
- Tool usage: list_directory (when available)
- Use case: agent receives current filesystem knowledge snapshot during execution

## 8. RAGAS Evaluation
Metrics collected:
- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

Results are shown in-app and exported to outputs/ragas_scores.csv with interpretation text.

## 9. Challenges and Learnings
- Balancing retrieval breadth and relevance for better faithfulness
- Ensuring agent responses stay grounded in retrieved evidence
- Handling MCP availability with graceful fallback

## 10. Submission Checklist
- Complete source code (exclude venv and .env)
- Documentation (this README plus diagrams)
- Minimum 5 screenshots in outputs/screenshots
- Architecture diagram and execution evidence

## 11. Screenshot Checklist (Rubric Mapped)
Capture and store screenshots under outputs/screenshots using the suggested names.

| # | Screenshot Purpose | Suggested File Name | Rubric Coverage |
|---|--------------------|---------------------|-----------------|
| 1 | Application startup with loaded UI | 01_startup.png | Documentation and Demonstration |
| 2 | Knowledge ingestion completed (docs and chunks visible) | 02_ingestion.png | RAG Implementation |
| 3 | Retrieved context panel showing top-k chunks and sources | 03_retrieval_context.png | RAG Implementation |
| 4 | MCP interaction panel showing filesystem tool output | 04_mcp_interaction.png | MCP Integration |
| 5 | Agent execution result showing Research -> Response -> Evaluation flow | 05_agent_workflow.png | CrewAI Multi-Agent Design |
| 6 | Final generated answer section | 06_final_answer.png | CrewAI Multi-Agent Design, Documentation and Demonstration |
| 7 | RAGAS score table with all 4 metrics | 07_ragas_scores.png | RAGAS Evaluation |
| 8 | Metric interpretation section | 08_ragas_interpretation.png | RAGAS Evaluation |

Minimum submission requirement is 5 screenshots, but all 8 are recommended for complete coverage.
