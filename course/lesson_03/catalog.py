"""Знакомые CSV-карточки превращаются в LangChain Documents."""

import csv
import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "data/products_ru.csv"


def load_catalog(path: Path = CATALOG) -> list[Document]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    documents, seen = [], set()
    for row in rows:
        product_id = row["id"].strip()
        if not product_id or product_id in seen or not row["description"].strip():
            raise ValueError("Нужны уникальные ID и непустые описания")
        seen.add(product_id)
        # Один товар — один документ. Способ разбиения в этом уроке фиксирован.
        text = (
            f"Артикул: {row['nm_id']}\nНазвание: {row['title']}\n"
            f"Категория: {row['category']}\nБренд: {row['brand']}\n"
            f"Цвет: {row['color']}\nОписание: {row['description']}"
        )
        documents.append(Document(page_content=text, metadata={
            "id": product_id, "title": row["title"], "category": row["category"],
            "source": row["source"], "dataset_source": row["dataset_source"],
        }))
    if not documents:
        raise ValueError("CSV пуст")
    return documents


def fingerprint(documents: list[Document], model: str) -> str:
    """Тексты, метаданные или модель изменились — нужен другой индекс."""
    data = {"format": 1, "model": model, "documents": [
        {"text": d.page_content, "metadata": d.metadata} for d in documents
    ]}
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
