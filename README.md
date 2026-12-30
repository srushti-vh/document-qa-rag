# Document Q&A with Retrieval and Evaluation

A small question answering system over a set of text notes. It splits the documents into chunks, finds the chunks that best match a question, and answers from those chunks with the source document named. The main point of the project is to measure how well the retrieval works.

The sample data is 12 short notes on machine learning topics (overfitting, metrics, class imbalance, transformers and others). To use your own notes, put `.txt` files in `corpus/` and update `eval.json`.

## Run it

```
pip install -r requirements.txt
python evaluate.py                    # compares TF-IDF and BM25 on 24 test questions
python evaluate.py --chunk-size 30    # try another chunk size
python ask.py "Why is accuracy misleading when one class dominates?"
pytest -q
```

Optional, needs internet the first time: `pip install sentence-transformers`, then `python evaluate.py --embeddings` adds a meaning-based retriever (all-MiniLM-L6-v2) to the comparison.

## How it works

- `retrieval.py` loads the `.txt` files and splits them into overlapping windows of words. It has three retrievers: TF-IDF (with word pairs), BM25 and an optional sentence-embedding retriever that uses cosine similarity.
- `ask.py` takes the top chunks, ranks their sentences by how many words they share with the question, and returns the best two with the source documents. The answer is extractive, so every word comes from a document. There is no language model.
- `evaluate.py` measures Hit@1, Hit@3 and MRR on `eval.json`, where each question has one correct document. It also prints the questions the best method got wrong.
- `test_rag.py` has 10 tests for chunking, ranking, citations, the "no answer" case and a minimum retrieval quality.

## Results

On the 24 questions with chunk size 45:

| Method | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| TF-IDF | 0.92 | 0.96 | 0.94 |
| BM25 | 0.92 | 0.96 | 0.95 |

Both methods miss the same two questions at rank 1. One example is "Why is accuracy misleading when one class dominates?", because the class imbalance note also talks about the majority class.

## Limits

- The test set is small. One question is about 4 percentage points, so the difference between TF-IDF and BM25 is not strong evidence.
- TF-IDF and BM25 match words, so they cannot find a document that has the same meaning but different words. That is why the optional embedding retriever is included.
- The corpus is 12 short notes that I wrote for testing, not a real document collection.
