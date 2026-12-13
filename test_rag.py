import json

import pytest

from ask import answer
from evaluate import evaluate, first_rank
from retrieval import BM25Retriever, TfidfRetriever, build_chunks, chunk_text, load_corpus, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What is the F1 Score?") == ["f1", "score"]


def test_chunk_text_overlaps_and_covers_all_words():
    words = [f"w{i}" for i in range(100)]
    chunks = chunk_text(" ".join(words), size=30, overlap=10)
    assert all(len(c.split()) <= 30 for c in chunks)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]  # neighbouring chunks share 10 words
    assert set(" ".join(chunks).split()) == set(words)  # nothing is lost


def test_short_text_is_one_chunk():
    assert chunk_text("just a few words") == ["just a few words"]


def test_first_rank():
    results = [{"doc": "a"}, {"doc": "b"}, {"doc": "c"}]
    assert first_rank(results, "b") == 2
    assert first_rank(results, "z") is None


@pytest.fixture(scope="module")
def chunks():
    return build_chunks(load_corpus("corpus"))


@pytest.mark.parametrize("retriever_class", [TfidfRetriever, BM25Retriever])
def test_retrievers_find_the_right_document(chunks, retriever_class):
    retriever = retriever_class(chunks)
    assert retriever.search("What does an AUC of 0.5 mean?", k=1)[0]["doc"] == "roc_auc"
    assert retriever.search("How do I choose the number of clusters?", k=1)[0]["doc"] == "kmeans"


@pytest.mark.parametrize("retriever_class", [TfidfRetriever, BM25Retriever])
def test_retrieval_quality_does_not_regress(chunks, retriever_class):
    with open("eval.json", encoding="utf-8") as f:
        questions = json.load(f)
    scores = evaluate(retriever_class(chunks), questions)
    assert scores["hit@3"] >= 0.9
    assert scores["mrr"] >= 0.85


def test_answer_cites_its_sources(chunks):
    text, sources = answer("What does an AUC of 0.5 mean?", BM25Retriever(chunks))
    assert "random guessing" in text
    assert "roc_auc" in sources


def test_answer_admits_when_nothing_matches(chunks):
    text, sources = answer("zzzz qqqq", BM25Retriever(chunks))
    assert sources == [] and "could not find" in text
