"""Дополнительный эксперимент E. Запуск из каталога проекта."""
import argparse

import pandas as pd
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from lab2 import ENCODING, evaluate, preprocess, top_five


def build_index(documents):
    """Обучить обе модели один раз на полном корпусе."""
    morph = MorphAnalyzer()
    cache = {}

    def prepare(texts):
        return [preprocess(text, morph, cache, True, True) for text in texts]

    def similarity(texts, **options):
        vectorizer = TfidfVectorizer(lowercase=False, **options)
        corpus = vectorizer.fit_transform(prepare(texts))
        return vectorizer, corpus

    titles = documents["title"].fillna("")
    # Первый компонент повторяет конфигурацию C.
    words = similarity(titles + " " + documents["text"].fillna(""),
                       token_pattern=r"(?u)\b\w+\b")
    # Второй компонент учитывает общие фрагменты слов в заголовках.
    chars = similarity(titles, analyzer="char_wb", ngram_range=(3, 5))
    ids = documents["document_id"].to_numpy(dtype=str)
    sections = documents["section"].to_numpy()

    def search(texts, section=None):
        requests = prepare(texts)

        def compare(model):
            vectorizer, corpus = model
            return cosine_similarity(vectorizer.transform(requests), corpus)

        scores = (compare(words) + compare(chars)) / 2
        results = []
        for row in scores:
            mask = row > 0
            if section is not None:
                mask &= sections == section
            results.append(top_five(row[mask], ids[mask]))
        return results

    return search


def hybrid_search(documents, queries):
    search = build_index(documents)
    return dict(zip(queries["query_id"], search(queries["query"].fillna(""))))


def interactive_search(documents):
    search = build_index(documents)
    cards = documents.set_index("document_id")
    sections = [None] + sorted(documents["section"].unique())
    while True:
        query = input("\nЗапрос (Enter для выхода): ").strip()
        if not query:
            return
        for number, name in enumerate(sections):
            print(number, name or "Все разделы")
        choice = input("Номер раздела (Enter — все): ").strip() or "0"
        if choice not in {str(i) for i in range(len(sections))}:
            print("Нет такого раздела. Повторите запрос.")
            continue
        matches = search([query], sections[int(choice)])[0]
        if not matches:
            print("Совпадений нет.")
        for rank, (doc, score) in enumerate(matches, 1):
            card = cards.loc[doc]
            print(f"{rank}. {doc} | {card.title} | {card.section} | {score:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Гибридный поиск E")
    parser.add_argument("--interactive", action="store_true", help="Поиск с выбором раздела")
    args = parser.parse_args()
    documents = pd.read_csv("data/documents.csv", encoding=ENCODING)
    if args.interactive:
        interactive_search(documents)
        return
    queries = pd.read_csv("data/queries.csv", encoding=ENCODING)
    rankings = hybrid_search(documents, queries)
    labels = pd.read_csv("data/dev_relevance.csv", encoding=ENCODING)
    relevance = labels.groupby("query_id")["relevant_document_id"].agg(set).to_dict()
    hit, mrr = evaluate(rankings, relevance)
    rows = [(qid, rank, doc, score) for qid, matches in rankings.items()
            for rank, (doc, score) in enumerate(matches, 1)]
    results = pd.DataFrame(rows, columns=["query_id", "rank", "document_id", "score"])
    metrics = pd.DataFrame([("E", hit, mrr)], columns=["configuration", "hit_at_5", "mrr_at_5"])
    for frame, path in [(results, "hybrid_results.csv"), (metrics, "hybrid_metrics.csv")]:
        frame.to_csv(path, encoding=ENCODING, index=False, float_format="%.8f")
    print(f"E: Hit@5 = {hit:.4f}, MRR@5 = {mrr:.4f}, строк выдачи: {len(rows)}")


if __name__ == "__main__":
    main()
