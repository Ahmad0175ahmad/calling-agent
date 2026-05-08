# app/modules/knowledge_base.py

import chromadb
import uuid
import structlog

from app.core.config import get_settings
from sentence_transformers import SentenceTransformer

settings = get_settings()
log = structlog.get_logger()


class KnowledgeBase:
    COLLECTION = "support_docs"
    TOP_K = 4

    def __init__(self, persist_dir: str = "./chroma_db"):
        self._chroma = chromadb.PersistentClient(path=persist_dir)
        self._col = self._chroma.get_or_create_collection(self.COLLECTION)

        self._use_local = not bool(settings.GEMINI_API_KEY)

        if not self._use_local:
            import google.generativeai as genai
            genai.configure(api_key=settings.GEMINI_API_KEY)
        else:
            self._local_model = SentenceTransformer(
                "paraphrase-multilingual-MiniLM-L12-v2"
            )

    def _embed_local(self, text: str) -> list[float]:
        emb = self._local_model.encode(text)
        return emb.tolist() if hasattr(emb, "tolist") else list(emb)

    def _embed_gemini(self, text: str) -> list[float]:
        import google.generativeai as genai

        result = genai.embed_content(
            model="models/embedding-001",
            content=text,
            task_type="retrieval_document",
        )
        return result["embedding"]

    def _embed(self, text: str) -> list[float]:
        return (
            self._embed_local(text)
            if self._use_local
            else self._embed_gemini(text)
        )

    def add_document(self, text: str, metadata: dict) -> str:
        doc_id = str(uuid.uuid4())
        embedding = self._embed(text)

        self._col.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[metadata],
        )

        log.info("kb.added", doc_id=doc_id, metadata=metadata)
        return doc_id

    def search(self, query: str, language: str = "en") -> list[dict]:
        q_emb = self._embed(query)
        where = {"language": language} if language else None

        res = self._col.query(
            query_embeddings=[q_emb],
            n_results=self.TOP_K,
            where=where,
        )

        documents = res.get("documents", [[]])
        metadatas = res.get("metadatas", [[]])
        distances = res.get("distances", [[]])

        results = []
        for d, m, dist in zip(
            documents[0] if documents else [],
            metadatas[0] if metadatas else [],
            distances[0] if distances else [],
        ):
            results.append(
                {
                    "text": d,
                    "metadata": m,
                    "distance": dist,
                }
            )

        log.info(
            "kb.search",
            query_preview=query[:50],
            hits=len(results),
        )

        return results