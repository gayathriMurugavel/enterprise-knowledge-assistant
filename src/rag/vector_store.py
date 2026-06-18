import hashlib
from typing import List

import numpy as np
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings


class LocalHashEmbeddings(Embeddings):
    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        # Deterministic local embedding to keep the project runnable without external model downloads.
        vec = np.zeros(self.dim, dtype=np.float32)
        words = text.lower().split()
        if not words:
            return vec.tolist()

        for w in words:
            digest = hashlib.sha256(w.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            vec[idx] += 1.0

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def build_vector_store(chunks, persist_dir: str, collection_name: str):
    embeddings = LocalHashEmbeddings()
    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    db.persist()
    return db


def load_vector_store(persist_dir: str, collection_name: str):
    embeddings = LocalHashEmbeddings()
    return Chroma(
        persist_directory=persist_dir,
        collection_name=collection_name,
        embedding_function=embeddings,
    )
