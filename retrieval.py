"""Load documents, split them into chunks and search them with three retrievers."""
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "if", "in", "is", "it", "my", "of", "on", "or", "should", "that", "the",
    "to", "what", "when", "which", "why", "with", "without",
}


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def load_corpus(folder):
    """Return a list of (doc_id, text) for every .txt file in the folder."""
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.txt"))]


def chunk_text(text, size=45, overlap=10):
    """Split text into word windows of `size` words that overlap by `overlap` words."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_chunks(corpus, size=45, overlap=10):
    """Return a list of dicts: {doc, text} for every chunk of every document."""
    return [
        {"doc": doc_id, "text": piece}
        for doc_id, text in corpus
        for piece in chunk_text(text, size, overlap)
    ]


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2), sublinear_tf=True, token_pattern=None)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, query, k=3):
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        return _top(scores, self.chunks, k)


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=3):
        return _top(np.asarray(self.bm25.get_scores(tokenize(query))), self.chunks, k)


class EmbeddingRetriever:
    """Optional: meaning-based search. Needs `pip install sentence-transformers` and internet
    on the first run to download the model."""
    name = "embeddings"

    def __init__(self, chunks, model_name="all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Install it with: pip install sentence-transformers") from error
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.matrix = self.model.encode([c["text"] for c in chunks], normalize_embeddings=True)

    def search(self, query, k=3):
        vector = self.model.encode([query], normalize_embeddings=True)[0]
        return _top(self.matrix @ vector, self.chunks, k)


def _top(scores, chunks, k):
    order = np.argsort(-scores, kind="stable")[:k]
    return [{"score": float(scores[i]), **chunks[i]} for i in order]


RETRIEVERS = {"tfidf": TfidfRetriever, "bm25": BM25Retriever, "embeddings": EmbeddingRetriever}


def make_retriever(name, chunks):
    return RETRIEVERS[name](chunks)
