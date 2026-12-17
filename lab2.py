import re

import numpy as np
import pandas as pd
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ENCODING = "utf-8-sig"
TOP_K = 5
WORD_PATTERN = re.compile(r"[а-яёa-z0-9]+")
# Служебные слова и частые местоимения в нормальной форме.
STOP_WORDS = frozenset(
    """
    а без бы в ведь весь во вот вы где да для до же за и из или к как какой ко
    когда кто ли мы на над не него нет ни но ну о об обо он она они оно от по
    под при про с сам себя свой со так такой там те тем то тот тут ты у уж уже
    хотя чем через что чтобы это этот я который указанный лишь только именно
    """.split()
)
CONFIGURATIONS = {
    "A": (False, False, (1, 1)),
    "B": (True, False, (1, 1)),
    "C": (True, True, (1, 1)),
    "D": (True, True, (1, 2)),
}


def describe(name, frame, id_column):
    print(f"\n{name}: {len(frame)} строк")
    print("Типы полей:", frame.dtypes.astype(str).to_dict())
    print("Пропуски:", frame.isna().sum().to_dict())
    print("Повторные строки:", frame.duplicated().sum())
    print(f"Уникальные {id_column}:", frame[id_column].nunique())
    print(f"Повторные {id_column}:", frame[id_column].duplicated().sum())


def tokenize(text):
    return WORD_PATTERN.findall(text.lower().replace("ё", "е"))


def preprocess(text, morph, lemma_cache, lemmatize, remove_stop_words):
    words = tokenize(text)
    if lemmatize:
        for word in words:
            if word not in lemma_cache:
                lemma_cache[word] = morph.parse(word)[0].normal_form.replace("ё", "е")
        words = [lemma_cache[word] for word in words]
    if remove_stop_words:
        words = [word for word in words if word not in STOP_WORDS]
    return " ".join(words)


def top_five(scores, document_ids):
    # При равных оценках порядок определяется идентификатором документа.
    indices = np.lexsort((document_ids, -scores))[:TOP_K]
    return [(str(document_ids[index]), float(scores[index])) for index in indices]


def baseline_search(query, document_words, document_ids):
    query_words = set(tokenize(query))
    if not query_words:
        return []
    scores = np.array([len(query_words & words) for words in document_words])
    return top_five(scores, document_ids)


def evaluate(rankings, relevance):
    hits = 0
    reciprocal_rank_sum = 0.0
    for query_id, relevant_ids in relevance.items():
        for rank, (document_id, _) in enumerate(rankings[query_id], start=1):
            if document_id in relevant_ids:
                hits += 1
                reciprocal_rank_sum += 1 / rank
                break
    return hits / len(relevance), reciprocal_rank_sum / len(relevance)


def main():
    documents = pd.read_csv("data/documents.csv", encoding=ENCODING)
    queries = pd.read_csv("data/queries.csv", encoding=ENCODING)
    labels = pd.read_csv("data/dev_relevance.csv", encoding=ENCODING)
    describe("documents.csv", documents, "document_id")
    describe("queries.csv", queries, "query_id")
    describe("dev_relevance.csv", labels, "query_id")
    print("Повторы содержимого документов:", documents.duplicated("text").sum())

    document_ids = documents["document_id"].to_numpy(dtype=str)
    query_ids = queries["query_id"].tolist()
    query_texts = queries["query"].fillna("").tolist()
    document_texts = (documents["title"].fillna("") + " " + documents["text"].fillna("")).tolist()
    relevance = labels.groupby("query_id")["relevant_document_id"].agg(set).to_dict()

    document_words = [set(tokenize(text)) for text in document_texts]
    baseline = {
        query_id: baseline_search(query, document_words, document_ids)
        for query_id, query in zip(query_ids, query_texts)
    }
    hit, mrr = evaluate(baseline, relevance)
    print(f"\nБазовый поиск: Hit@5 = {hit:.6f}, MRR@5 = {mrr:.6f}")
    print("TOP-5 базового поиска на открытых запросах (ID, число совпадений):")
    for query_id in relevance:
        print(query_id, baseline[query_id])

    morph = MorphAnalyzer()
    lemma_cache = {}
    metrics = []
    rankings_by_configuration = {}
    for configuration, (lemmatize, remove_stop_words, ngrams) in CONFIGURATIONS.items():
        prepared_documents = [
            preprocess(text, morph, lemma_cache, lemmatize, remove_stop_words)
            for text in document_texts
        ]
        prepared_queries = [
            preprocess(text, morph, lemma_cache, lemmatize, remove_stop_words)
            for text in query_texts
        ]
        vectorizer = TfidfVectorizer(
            lowercase=False, token_pattern=r"(?u)\b\w+\b", ngram_range=ngrams
        )
        document_vectors = vectorizer.fit_transform(prepared_documents)
        query_vectors = vectorizer.transform(prepared_queries)
        similarities = cosine_similarity(query_vectors, document_vectors)
        rankings = {
            query_id: top_five(scores, document_ids)
            for query_id, scores in zip(query_ids, similarities)
        }
        rankings_by_configuration[configuration] = rankings
        hit, mrr = evaluate(rankings, relevance)
        metrics.append((configuration, hit, mrr))

    # Выбор по MRR@5, при равенстве по Hit@5, затем по порядку A–D.
    selected, _, _ = max(metrics, key=lambda row: (row[2], row[1]))
    result_rows = [
        (query_id, rank, document_id, score)
        for query_id, ranking in rankings_by_configuration[selected].items()
        for rank, (document_id, score) in enumerate(ranking, start=1)
    ]
    results = pd.DataFrame(result_rows, columns=["query_id", "rank", "document_id", "score"])
    experiments = pd.DataFrame(metrics, columns=["configuration", "hit_at_5", "mrr_at_5"])
    results.to_csv("search_results.csv", index=False, encoding=ENCODING, float_format="%.8f")
    experiments.to_csv("experiment_metrics.csv", index=False, encoding=ENCODING, float_format="%.8f")
    print("\n" + experiments.to_string(index=False))
    print(f"Выбрана конфигурация {selected}. Сохранено результатов: {len(results)}.")


if __name__ == "__main__":
    main()
