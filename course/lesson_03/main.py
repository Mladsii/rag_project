"""Запуск: python -m course.lesson_03.main --help"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAIError

from .catalog import ROOT, load_catalog
from .search import MODEL, cached_embeddings, lexical, open_dense, retrievers


def show(name, documents):
    print(f"\n{name.upper()}")
    if not documents:
        print("Совпадений нет")
    for position, doc in enumerate(documents, 1):
        print(f"{position}. [{doc.metadata['id']}] {doc.metadata['title']}")
        print("  Источник:", doc.metadata["source"])
        print("  Текст:", doc.page_content.replace("\n", " ")[:260])


def main():
    parser = argparse.ArgumentParser(description="Урок 3: LangChain dense / BM25 / hybrid")
    parser.add_argument("mode", choices=["inspect", "bm25", "index", "compare", "evaluate"])
    parser.add_argument("--query", default="Нужна рубашка в клетку с капюшоном из 100% хлопка")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Сохранить реальный прогон evaluate как JSON")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k должен быть положительным")
    documents = load_catalog()
    if args.mode == "inspect":
        print("LangChain Documents:", len(documents), "| одна карточка = один документ")
        print(documents[0])
        return
    if args.mode == "bm25":
        show("BM25, локально, без API", lexical(documents, args.top_k).invoke(args.query))
        return
    load_dotenv(ROOT / ".env", override=False)
    # Tracing включают отдельно осознанно; ключ OpenAI в нём не нужен.
    if not os.getenv("OPENAI_API_KEY", "").strip():
        parser.error("Добавь OPENAI_API_KEY в локальный .env проекта")
    print("Модель:", MODEL)
    print("API: тексты отсутствующих в кеше карточек и вопросов. Генерации ответа здесь нет.")
    print("Qdrant и кеш локальные; повтор той же строки использует сохранённый вектор.")
    client, store = open_dense(documents, cached_embeddings())
    try:
        if args.mode == "index":
            print("Точек в коллекции:", client.count(store.collection_name, exact=True).count)
            return
        candidates = max(10, args.top_k)
        methods = retrievers(store, documents, candidates)
        if args.mode == "compare":
            print("Вопрос:", args.query)
            for name, retriever in methods.items():
                show(name, retriever.invoke(args.query)[:args.top_k])
            print("Проверяем факты вручную. Ранг и score не являются вероятностью ответа.")
            return
        cases = json.loads((ROOT / "data/eval_cases.json").read_text(encoding="utf-8"))
        report = {"model": MODEL, "collection": store.collection_name, "top_k": args.top_k, "candidates": candidates,
                  "dataset": "development set; labels incomplete", "results": []}
        for case in cases:
            for name, retriever in methods.items():
                hits = retriever.invoke(case["question"])
                positive = set(case["known_positive_document_ids"])
                position = next((i for i, d in enumerate(hits, 1) if d.metadata["id"] in positive), None)
                # Отсутствие среди кандидатов не означает отсутствие во всём индексе.
                report["results"].append({"case": case["id"], "method": name,
                    "top_ids": [d.metadata["id"] for d in hits[:args.top_k]],
                    "known_positive_hit": (position is not None and position <= args.top_k) if positive else None,
                    "position_in_candidates": position})
        for name in methods:
            rows = [r for r in report["results"] if r["method"] == name and r["known_positive_hit"] is not None]
            print(name, f"known-positive Hit@{args.top_k}:", sum(r["known_positive_hit"] for r in rows), "/", len(rows))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("Отчёт сохранён:", args.output)
    finally:
        client.close()


if __name__ == "__main__":
    try:
        main()
    except OpenAIError:
        raise SystemExit("OpenAI API: запрос не выполнен. Проверь ключ, доступ и лимиты; готовый кеш сохранён.") from None
