# RAG Answer Quality Lab

A small retrieval-augmented Q&A system over 22 privacy and compliance-law documents, plus an
evaluation harness that measures **retrieval hit-rate** and **answer faithfulness**, and checks
whether the automatic faithfulness checks agree with a human.

**Results:** [`results/RESULTS.md`](results/RESULTS.md) · **Write-up:** [`WRITEUP.md`](WRITEUP.md)

Retrieval and evaluation code is adapted from my earlier project
[RAGNova](https://github.com/aarohi1822/RagNova). In RAGNova the LLM judge rated every answer
"faithful" (Cohen's kappa 0.00 against my labels), so this lab adds a second, sentence-level NLI
check and re-tests both against human labels.

## What it does

```
question ─┬─ BM25 top-20 ──┐
          └─ FAISS top-20 ─┴─ RRF fusion ─ cross-encoder rerank ─ top 3 passages ─ Llama 3.1 8B ─ answer or "I don't know"
```

| Part | Implementation |
|---|---|
| Corpus | 22 English Wikipedia articles on privacy, security and compliance law (16 from RAGNova + 6 new), chunked into 400-character passages with 50-character overlap |
| Retrieval | BM25 (`rank_bm25`), FAISS with `all-MiniLM-L6-v2` embeddings, Reciprocal Rank Fusion (k=60), `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker |
| Generation | `openai/gpt-oss-20b` on Groq (low reasoning effort), temperature 0, told to answer only from the passages or say "I don't know" |
| Eval set | 60 questions: 48 single-passage, 4 needing two documents, 8 unanswerable. Each has a gold answer and gold evidence quotes |
| Retrieval metrics | Hit@1/3/5/10, MRR@10, "both documents in top 5" for two-document questions, bootstrap 95% CIs |
| Faithfulness | (A) LLM judge; (B) sentence-level NLI with `cross-encoder/nli-deberta-v3-small`. Both compared with 30 human labels (accuracy, Cohen's kappa) |
| Answer quality | correctness against the gold answer, correct "I don't know" rate on unanswerable questions, false "I don't know" rate |
| Failure analysis | every failed answer listed with a suggested cause, then categorised by hand |

## How to run

Python 3.12 and a free Groq API key ([console.groq.com](https://console.groq.com)).

```bash
git clone https://github.com/aarohi1822/rag-quality-lab.git
cd rag-quality-lab
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your key in .env

python -m rag.corpus --fetch    # downloads the 6 extra articles once, chunks all 22 -> data/passages.jsonl
python -m eval.eval_set         # checks every gold evidence quote is found in the corpus
pytest -q                       # unit + smoke tests (no models, no key)

python -m eval.retrieval_eval   # retrieval table          -> results/retrieval.md
python -m eval.generate         # 60 answers via Groq       -> results/answers.jsonl
python -m eval.faithfulness     # judge + NLI + correctness -> results/faithfulness.jsonl
python -m eval.label_sheet      # 30 answers to label       -> results/labels/labeling_sheet.csv
#   fill the "faithful" column (yes / no / unsure), save as CSV
python -m eval.agreement        # methods vs human labels   -> results/agreement.md
python -m eval.failures         # failed answers            -> results/failures.csv
#   fill final_category and note for each row
python -m eval.report           # everything                -> results/RESULTS.md
```

Ask a single question: `python -m rag.answer "When did the AI Act enter into force?"`

Or use the Makefile: `make retrieval`, `make answers`, ... (`DEVICE=mps` on an Apple-silicon Mac).

**Reproducibility.** The document text is committed, so the corpus does not change when Wikipedia
does. LLM calls use temperature 0 and are cached in `results/llm_cache.jsonl`, so re-running the
scripts gives the same answers without new API calls (delete the cache to call Groq again).
Bootstrap CIs and the labelling sample are seeded.

## How the eval set works

`data/eval_set.jsonl`, one question per line:

```json
{"qid": "q039", "type": "single", "style": "lexical", "docs": ["ai_act"],
 "question": "On what date did the AI Act enter into force?",
 "gold_answer": "1 August 2024.",
 "evidence": ["The regulation entered into force on 1 August 2024"], "checked": true}
```

Gold evidence is stored as **exact quotes**, not passage ids. `eval/eval_set.py` finds every
passage containing the quote; those are the gold passages. Overlapping chunks can both contain a
quote, and both count. Labels stay valid if the chunk size is changed.

- `lexical` questions reuse the document's wording; `paraphrase` questions reword it.
- `multi` questions need one fact from each of two documents (e.g. which law came first).
- `unanswerable` questions ask about things not in any document (e.g. Kenya's data law);
  some are near-misses where a related word appears (Japan, South Africa, HIPAA encryption).

## Repository layout

```
rag/corpus.py          fetch + chunk documents
rag/retrieve.py        BM25, FAISS, RRF hybrid, cross-encoder rerank
rag/llm.py             Groq client with retries and cache
rag/answer.py          prompt + "I don't know" detection
eval/eval_set.py       load eval set, resolve evidence quotes to gold passages
eval/metrics.py        Hit@k, MRR, bootstrap CI, Cohen's kappa (pure Python, tested)
eval/retrieval_eval.py retrieval table
eval/generate.py       answers for all questions
eval/faithfulness.py   LLM judge, NLI check, correctness grading
eval/label_sheet.py    blind human-labelling sheet
eval/agreement.py      methods vs human labels
eval/failures.py       failure list with suggested categories
eval/report.py         results/RESULTS.md
data/                  documents, passages, eval set, sources (with Wikipedia revision ids)
results/               all outputs
tests/                 unit tests and a fake-model smoke test of the whole pipeline
```

## Limitations

- One domain, 60 questions: Hit@5 confidence intervals are roughly ±0.1, so small differences
  between retrieval set-ups are not significant.
- The questions were drafted with AI from the passages, and all 60 were then checked against their source passages. Questions written
  by reading the passage tend to share its wording, which favours keyword search (BM25).
- Only 30 human labels, from one annotator.
- The correctness grader is the same LLM family as the generator.
- The NLI threshold (0.5) is a default, not tuned on held-out data.

## AI usage

Most of the code and the first draft of the 60 eval questions were generated with Claude
(Anthropic), adapting code from my RAGNova project. I reviewed and ran all of it; all 60 questions and gold answers were checked
against their source passages; I wrote the 30 human faithfulness labels
myself, and assigned the final failure categories myself.

## Licence

Code: MIT. Document text in `data/docs/` is from Wikipedia, CC BY-SA 4.0. Revision ids are in
`data/sources.json`.
