"""Measure how well each retriever finds the right document.

Metrics, over the questions in eval.json (each question has one correct document):
  Hit@1  share of questions where the top result comes from the correct document
  Hit@3  share where the correct document appears in the top 3 distinct results
  MRR    mean reciprocal rank of the first result from the correct document

Run:  python evaluate.py
      python evaluate.py --embeddings     (also tests the embedding retriever)
      python evaluate.py --chunk-size 30  (try a different chunk size)
"""
import argparse
import json

from retrieval import build_chunks, load_corpus, make_retriever


def first_rank(results, gold):
    """1-based rank of the first result whose document is `gold`, or None."""
    for rank, result in enumerate(results, start=1):
        if result["doc"] == gold:
            return rank
    return None


def evaluate(retriever, questions, depth=10):
    ranks = []
    for item in questions:
        results = retriever.search(item["question"], k=depth)
        ranks.append(first_rank(results, item["doc"]))
    n = len(ranks)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "missed": [q["question"] for q, r in zip(questions, ranks) if r != 1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="corpus")
    parser.add_argument("--questions", default="eval.json")
    parser.add_argument("--chunk-size", type=int, default=45)
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument("--embeddings", action="store_true")
    args = parser.parse_args()

    chunks = build_chunks(load_corpus(args.corpus), args.chunk_size, args.overlap)
    with open(args.questions, encoding="utf-8") as f:
        questions = json.load(f)
    print(f"{len(chunks)} chunks, {len(questions)} questions, chunk size {args.chunk_size}\n")

    names = ["tfidf", "bm25"] + (["embeddings"] if args.embeddings else [])
    results = {}
    print(f"{'method':<12}{'Hit@1':>8}{'Hit@3':>8}{'MRR':>8}")
    for name in names:
        scores = evaluate(make_retriever(name, chunks), questions)
        results[name] = scores
        print(f"{name:<12}{scores['hit@1']:>8.2f}{scores['hit@3']:>8.2f}{scores['mrr']:>8.2f}")

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results.json. Questions the best method missed at rank 1:")
    best = max(results, key=lambda n: results[n]["mrr"])
    for q in results[best]["missed"] or ["(none)"]:
        print(f"  [{best}] {q}")


if __name__ == "__main__":
    main()
