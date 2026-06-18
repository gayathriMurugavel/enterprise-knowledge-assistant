from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader


def load_documents(knowledge_dir: str):
    docs = []
    base = Path(knowledge_dir)
    if not base.exists():
        return docs

    for path in base.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
        elif suffix == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
    return docs
