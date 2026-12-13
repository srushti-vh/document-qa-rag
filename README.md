# Document Q&A with Retrieval and Evaluation

A small retrieval-augmented question answering system built to measure retrieval quality, not just to demo it.
It splits documents into chunks, searches them with three methods, answers from the retrieved text and cites the source document.

The sample corpus is 12 short notes on machine learning topics (overfitting, metrics, class imbalance, transformers and others). Replace the files in `corpus/` with your own `.txt` notes to use it on other material, and update `eval.json` to match.

## Run it

```
pip install -r requirements.txt
python evaluate.py                       # compares TF-IDF and BM25 on 24 test questions
python evaluate.py --chunk-size 30       # try another chunk size
python ask.py "Why is accuracy misleading when one class dominates?"
pytest -q
```

Optional, needs internet on the first run: `pip install sentence-transformers`, then `python evaluate.py --embeddings` adds a meaning-based retriever (all-MiniLM-L6-v2) to the comparison.

## How it works

- `retrieval.py` loads `.txt` files, splits them into overlapping word windows, and offers three retrievers: TF-IDF with word pairs, BM25, and an optional sentence-embedding retriever using cosine similarity.
- `ask.py` takes the top chunks, ranks their sentences by overlap with the question, returns the best two and lists the source documents. It is extractive on purpose: every word of the answer comes from a document, so there is nothing made up. A language model can be added at this step.
- `evaluate.py` measures Hit@1, Hit@3 and MRR over `eval.json`, where each question has one correct document, and prints the questions the best method got wrong.
- `test_rag.py` tests chunking, ranking, citations, the "no answer" case, and that quality does not fall below a set level.

## Things to know and be ready to explain

- The evaluation set is small (24 questions), so a difference of one question is 4 percentage points. Treat differences between methods as weak evidence, not proof.
- Both methods miss "Why is accuracy misleading when one class dominates?" at rank 1 because the class imbalance note also talks about the majority class. Look at your own misses in the `evaluate.py` output: this error analysis is the most interesting part.
- Keyword methods (TF-IDF, BM25) cannot match questions that share meaning but no words with the document. That is the reason to try the embedding retriever.
- Ideas to extend: add an embedding retriever result to the comparison, combine BM25 and embeddings, add a language model step that must quote its sources, and measure answer quality separately from retrieval quality.
