"""Ask a question and get an answer built only from the retrieved documents.

The answer is extractive: it picks the sentences from the top chunks that best match the
question and shows which document each came from. No language model is needed.

Run:  python ask.py "Why is accuracy misleading on imbalanced data?" --method bm25
"""
import argparse
import re

from retrieval import build_chunks, load_corpus, make_retriever, tokenize


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def answer(question, retriever, k=3, max_sentences=2):
    """Return (answer_text, sources). Sentences are ranked by overlap with the question."""
    results = retriever.search(question, k=k)
    wanted = set(tokenize(question))
    candidates = []
    for result in results:
        for sentence in split_sentences(result["text"]):
            overlap = len(wanted & set(tokenize(sentence)))
            candidates.append((overlap, result["score"], sentence, result["doc"]))
    candidates.sort(key=lambda c: (-c[0], -c[1]))
    chosen, seen = [], set()
    for overlap, _, sentence, doc in candidates:
        if overlap == 0 or sentence in seen:
            continue
        seen.add(sentence)
        chosen.append((sentence, doc))
        if len(chosen) == max_sentences:
            break
    if not chosen:
        return "I could not find an answer in the documents.", []
    return " ".join(s for s, _ in chosen), sorted({d for _, d in chosen})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--corpus", default="corpus")
    parser.add_argument("--method", choices=["tfidf", "bm25", "embeddings"], default="bm25")
    args = parser.parse_args()

    chunks = build_chunks(load_corpus(args.corpus))
    text, sources = answer(args.question, make_retriever(args.method, chunks))
    print(text)
    if sources:
        print("\nSources:", ", ".join(sources))


if __name__ == "__main__":
    main()
