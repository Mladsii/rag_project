# RAG → LangChain → агенты

Учебный курс и pet-проект на Python: помощник магазина одежды. На знакомом
каталоге последовательно разбираем поиск, инструменты, память, MCP и делегирование.

## Уже есть

- [Урок 1: базовый RAG](native_rag.ipynb), Jupyter/Colab-ноутбук.
- [Урок 2: чанкинг и контекст](02_chunking_strategies.ipynb), ноутбук.
- [Урок 3: LangChain, Qdrant и hybrid search](course/lesson_03/README.md), Python-приложение.

[Полный порядок курса и статус этапов](course/README.md). Будущие уроки отмечены
как план; готовый опыт и результаты не приписываются нереализованным этапам.

## Быстрый старт третьего урока

Из корня репозитория, Python 3.13:

```bash
python3.13 -m venv .venv-course
source .venv-course/bin/activate
python -m pip install -r course/lesson_03/requirements.txt
python -m course.lesson_03.main inspect
python -m course.lesson_03.main bm25 --query "165778762"
```

Для dense/hybrid нужен локальный `.env` с `OPENAI_API_KEY`. Если его ещё нет,
скопируй шаблон `course/lesson_03/.env.example` и заполни ключ в редакторе.
Затем следуй четырём действиям в инструкции урока. Первые команды выше API не
вызывают. Векторы хранятся на диске; новые тексты и вопросы отправляются в API.

## Данные

В `data/` — 30 исторических карточек из публичного
[набора Wildberries](https://huggingface.co/datasets/nyuuzyou/wb-products), описание
выборки и вопросы для учебных проверок. Текущие цены, наличие и доставка неизвестны.
Это маленький development set, а не доказательство production-качества.

## Секреты и границы

Ключи, `.env`, виртуальные окружения и кеши не публикуются. Старые ноутбуки
используют свои зависимости из корневого `requirements.txt`; третий урок — своё
окружение. Другие сервисы и базы компьютера проект не изменяет.
