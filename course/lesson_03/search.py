"""Три retriever с одинаковым интерфейсом LangChain .invoke(question)."""

import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.storage import LocalFileStore
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from pydantic import ConfigDict
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from .catalog import ROOT, fingerprint

MODEL = "text-embedding-3-small"
CACHE = ROOT / ".course_cache/lesson_03"


def words(text: str) -> list[str]:
    # Это токены BM25 (слова), а не BPE-токены OpenAI. Морфологию пока не решаем.
    return re.findall(r"\w+(?:[-']\w+)*", text.casefold().replace("ё", "е"))


class LexicalRetriever(BaseRetriever):
    """Небольшой адаптер rank-bm25 к интерфейсу LangChain."""

    documents: list[Document]
    k: int = 10
    scorer: BM25Okapi
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        scores = self.scorer.get_scores(words(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        # Нулевой BM25 не выдаём за совпадение. Dense всё равно вернёт ближайшие.
        return [self.documents[i] for i in order if scores[i] > 0][:self.k]


def lexical(documents: list[Document], k: int = 10) -> LexicalRetriever:
    return LexicalRetriever(documents=documents, k=k,
                            scorer=BM25Okapi([words(d.page_content) for d in documents]))


def cached_embeddings() -> Embeddings:
    base = OpenAIEmbeddings(model=MODEL, max_retries=0, request_timeout=60,
                            check_embedding_ctx_length=False)
    return CacheBackedEmbeddings.from_bytes_store(
        base, LocalFileStore(str(CACHE / "embeddings")), namespace=MODEL + "-",
        query_embedding_cache=True, key_encoder="sha256",
    )


def open_dense(
    documents: list[Document], embeddings: Embeddings, *,
    path: Path = CACHE / "qdrant", model: str = MODEL, dimensions: int = 1536,
) -> tuple[QdrantClient, QdrantVectorStore]:
    # Не удаляем старые коллекции: для другого содержимого создаётся новое имя.
    collection = "catalog03_" + fingerprint(documents, model)[:24]
    path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(path))
    try:
        if not client.collection_exists(collection):
            client.create_collection(collection, vectors_config=models.VectorParams(
                size=dimensions, distance=models.Distance.COSINE))
        config = client.get_collection(collection).config.params.vectors
        if not isinstance(config, models.VectorParams) or config.size != dimensions or config.distance != models.Distance.COSINE:
            raise ValueError("Конфигурация коллекции не соответствует модели")
        # Проверку размерности сделали явно: конструктору не нужен API-вызов на dummy_text.
        store = QdrantVectorStore(client, collection, embedding=embeddings,
                                  validate_collection_config=False)
        ids = [str(uuid5(NAMESPACE_URL, collection + ":" + d.metadata["id"])) for d in documents]
        existing = {str(point.id) for point in client.retrieve(collection, ids, with_payload=False, with_vectors=False)}
        missing = [(doc, point_id) for doc, point_id in zip(documents, ids) if point_id not in existing]
        if missing:
            print(f"Индекс: {len(missing)} новых карточек. В API уйдут их тексты.")
            store.add_documents([d for d, _ in missing], ids=[i for _, i in missing])
        else:
            print("Индекс открыт с диска; эмбеддинги карточек повторно не считаем.")
        return client, store
    except Exception:
        client.close()
        raise


def retrievers(store: QdrantVectorStore, documents: list[Document], k: int = 10):
    dense = store.as_retriever(search_kwargs={"k": k})
    bm25 = lexical(documents, k)
    # RRF объединяет позиции, а не складывает несопоставимые BM25 и cosine.
    hybrid = EnsembleRetriever(retrievers=[dense, bm25], weights=[0.5, 0.5], c=60, id_key="id")
    return {"dense": dense, "bm25": bm25, "hybrid": hybrid}
