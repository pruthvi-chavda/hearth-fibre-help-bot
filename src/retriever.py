import re
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.loader import Article


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index(articles: list[Article]) -> dict:
    tokenized_docs = [tokenize(a.searchable_text) for a in articles]
    bm25 = BM25Okapi(tokenized_docs)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([a.searchable_text for a in articles])

    dates = [a.last_updated for a in articles]
    return {
        "articles": articles,
        "bm25": bm25,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "min_date": min(dates),
        "max_date": max(dates),
    }


def retrieve_articles(query: str, index: dict, top_k: int = 8) -> list[tuple[Article, float]]:
    articles: list[Article] = index["articles"]

    # 1. BM25 lexical scores
    bm25_scores = index["bm25"].get_scores(tokenize(query))

    # 2. TF-IDF unigram+bigram cosine scores
    query_vec = index["vectorizer"].transform([query])
    tfidf_scores = cosine_similarity(query_vec, index["tfidf_matrix"]).flatten()

    # 3. Reciprocal Rank Fusion (RRF) over articles with positive signal
    rrf_scores = [0.0] * len(articles)

    bm25_order = sorted(range(len(articles)), key=lambda i: bm25_scores[i], reverse=True)
    for rank, idx in enumerate(bm25_order[:15]):
        if bm25_scores[idx] > 0:
            rrf_scores[idx] += 1.0 / (60 + rank + 1)

    tfidf_order = sorted(range(len(articles)), key=lambda i: tfidf_scores[i], reverse=True)
    for rank, idx in enumerate(tfidf_order[:15]):
        if tfidf_scores[idx] > 0:
            rrf_scores[idx] += 1.0 / (60 + rank + 1)

    # 4. Small recency tie-breaker so newer duplicate policies rank above older ones
    span_days = max((index["max_date"] - index["min_date"]).days, 1)
    for idx, score in enumerate(rrf_scores):
        if score > 0:
            recency_ratio = (articles[idx].last_updated - index["min_date"]).days / span_days
            rrf_scores[idx] += 0.001 * recency_ratio

    ranked = sorted(
        [(articles[i], rrf_scores[i]) for i in range(len(articles)) if rrf_scores[i] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked[:top_k]