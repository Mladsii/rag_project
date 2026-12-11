"""Локальные проверки логики; настоящего OpenAI API здесь нет."""

import hashlib

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from course.lesson_03.catalog import fingerprint, load_catalog
from course.lesson_03.search import lexical, open_dense, words


def docs():
    return [Document(page_content=text, metadata={"id": str(i), "title": text, "source": "demo"})
            for i, text in enumerate(["Артикул 12345 рубашка", "Шерстяное пальто", "Синие брюки", "Белая футболка"])]


class TestVectors(Embeddings):
    """Заведомо искусственные векторы только для проверки хранения."""
    __test__ = False

    def __init__(self):
        self.document_count = 0

    def embed_documents(self, texts):
        self.document_count += len(texts)
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [float(v) + 1 for v in hashlib.sha256(text.encode()).digest()[:4]]


def test_catalog_has_valid_sources():
    items = load_catalog()
    assert len(items) == 30
    assert len({d.metadata["id"] for d in items}) == 30
    assert all(d.metadata["source"].startswith("https://") for d in items)


def test_lexical_exact_article_and_absent_term():
    retriever = lexical(docs(), k=3)
    assert retriever.invoke("12345")[0].metadata["id"] == "0"
    assert retriever.invoke("несуществующийтермин") == []
    assert words("ЁЛКА AL'TEGO 12345") == ["елка", "al'tego", "12345"]


def test_fingerprint_covers_model_metadata_and_text():
    a = docs()
    base = fingerprint(a, "model")
    assert base != fingerprint(a, "other-model")
    a[0].metadata["source"] = "changed"
    assert base != fingerprint(a, "model")
    a = docs()
    a[0].page_content += " changed"
    assert base != fingerprint(a, "model")


def test_qdrant_persists_without_reembedding(tmp_path):
    embeddings = TestVectors()
    client, store = open_dense(docs(), embeddings, path=tmp_path, model="test", dimensions=4)
    assert embeddings.document_count == 4
    assert client.count(store.collection_name, exact=True).count == 4
    client.close()
    second = TestVectors()
    client, store = open_dense(docs(), second, path=tmp_path, model="test", dimensions=4)
    try:
        assert second.document_count == 0
        assert store.similarity_search("рубашка", k=1)
        # Удаляем одну точку, затем проверяем восстановление частичного индекса.
        point_id = client.scroll(store.collection_name, limit=1)[0][0].id
        client.delete(store.collection_name, [point_id])
    finally:
        client.close()
    third = TestVectors()
    client, store = open_dense(docs(), third, path=tmp_path, model="test", dimensions=4)
    try:
        assert third.document_count == 1
        assert client.count(store.collection_name, exact=True).count == 4
    finally:
        client.close()


class OrderedRetriever(BaseRetriever):
    results: list[Document]

    def _get_relevant_documents(self, query, *, run_manager):
        return self.results


def test_rrf_merges_by_id_not_identical_text():
    a = Document(page_content="одинаковый текст", metadata={"id": "a"})
    b = Document(page_content="одинаковый текст", metadata={"id": "b"})
    fusion = EnsembleRetriever(retrievers=[OrderedRetriever(results=[a, b]), OrderedRetriever(results=[b])],
                               weights=[0.5, 0.5], c=60, id_key="id")
    result = fusion.invoke("query")
    assert [d.metadata["id"] for d in result] == ["b", "a"]
