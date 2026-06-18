import os
from dataclasses import dataclass


@dataclass
class AppConfig:
    model: str = os.getenv("MODEL", "ollama/phi4-mini:latest")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_api_key: str = os.getenv("OLLAMA_API_KEY", "ollama")
    knowledge_dir: str = os.getenv("KNOWLEDGE_DIR", "data/knowledge")
    chroma_dir: str = os.getenv("CHROMA_DIR", ".chroma")
    collection_name: str = os.getenv("CHROMA_COLLECTION", "enterprise_knowledge")
    top_k: int = int(os.getenv("TOP_K", "4"))
    mcp_root: str = os.getenv("MCP_ROOT", "data/knowledge")


CONFIG = AppConfig()
