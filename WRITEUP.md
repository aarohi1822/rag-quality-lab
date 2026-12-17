# What failed and why

**What I built.** A RAG system over 22 privacy and compliance-law documents (1,918 passages):
hybrid BM25 + FAISS retrieval fused with RRF, cross-encoder reranking, top 3 passages to
`gpt-oss-20b` on Groq. I built an eval harness for it: 60 questions with gold answers and
evidence quotes (48 single-document, 4 two-document, 8 unanswerable). It measures retrieval
hit-rate and answer faithfulness, and tests two automatic faithfulness checks against my own labels.

## Results

**Retrieval** (52 answerable questions, 95% bootstrap CI in brackets)

| Set-up | Hit@1 | Hit@5 | MRR@10 | Both@5 (2-doc) |
|---|---|---|---|---|
| BM25 | 0.577 | 0.788 [0.67–0.90] | 0.680 | 0.50 |
| FAISS | 0.365 | 0.712 [0.58–0.83] | 0.520 | 0.00 |
| Hybrid (RRF) | 0.519 | 0.788 [0.67–0.88] | 0.653 | 0.25 |
| Hybrid + rerank | 0.827 | 0.942 [0.87–1.00] | 0.879 | 0.25 |

**Answers**: correct 38/52 (plus 6 partial) · correct "I don't know" on unanswerable 8/8 ·
false "I don't know" 7/52

**Faithfulness checks vs my 30 labels** (I labelled 28 faithful, 2 unfaithful)

| Method | Accuracy | Cohen's kappa [95% CI] | Says "faithful" |
|---|---|---|---|
| LLM judge (gpt-oss-120b) | 0.93 | 0.46 [−0.07 to 1.00] | 93% |
| Sentence NLI (0.5) | 0.60 | 0.03 [−0.18 to 0.26] | 60% |
| Always "faithful" | 0.93 | 0.00 | 100% |

## What failed and why

29 of 60 answers were flagged by at least one check. My final categories:

| Cause | Count | Example |
|---|---|---|
| Not a real failure (NLI false alarm, or correct but incomplete) | 20 | q001: "Article 27." is correct, but NLI can't verify a fragment without the question |
| Passage retrieved, but the model said "I don't know" | 4 | q019: the July 1, 2013 date was in the context; the model abstained |
| Hallucination | 2 | q041: gold passage not retrieved; instead of abstaining, the model turned a GDPR non-personal-data line into an AI Act scope claim |
| Retrieval miss | 2 | q037: DSA compliance deadline not in the top 3 → "I don't know" |
| Needed two documents, only one retrieved | 1 | q050: only NIST CSF passages retrieved, so PCI DSS vs NIST couldn't be compared |

Two thirds of the "failures" were failures of the metric, not the system. Sentence-level NLI
flagged 11 answers I judged faithful, almost all short correct answers ("Article 27.",
"December 2004."), because a bare fragment can't be entailed without the question. The real
system problem is over-caution: 7 of 52 answerable questions got "I don't know", 4 of them with
the gold passage in context. The one hallucination that matters (q041) happened exactly when
retrieval missed. The correctness grader also missed one: it marked q007 correct although the
answer misattributes who negotiated the withdrawal.

## What didn't work

- **Hybrid RRF added nothing over BM25** on Hit@5 (0.788 both) and lowered MRR, because the
  weaker FAISS list pulled good BM25 hits down. Only reranking helped (+15 points Hit@5).
- **The reranker hurt two-document questions**: Both@5 fell from 0.50 (BM25) to 0.25, because it
  fills the top with passages from one document.
- **Neither faithfulness check is validated.** The judge matches the always-"faithful" baseline on
  accuracy, and its kappa CI includes 0: with only 2 unfaithful answers in 30, no check can be
  validated. No NLI threshold worked either (best kappa 0.10, and that was tuned on the same labels).
- **Eval bias toward BM25**: lexical questions reuse the documents' wording. FAISS scored 0.909 on
  lexical but 0.567 on paraphrased questions.

## What I'd do next

- Split comparison questions into two sub-queries, or keep the top passage per document after reranking.
- Prompt the model to answer when the passage contains the fact, and measure false abstention again.
- Label 100+ answers with more deliberately unfaithful ones, and tune the NLI threshold on held-out labels.
- Give NLI the question plus answer as the hypothesis, instead of the bare answer sentence.

## Notes

`llama-3.1-8b-instant` (used in my earlier RAGNova project) was shut down by Groq on 16 Aug 2026,
so answers come from `gpt-oss-20b` and are judged by the larger `gpt-oss-120b` to avoid
self-grading. 60 questions is small: differences under about 0.08 in Hit@5 are within noise.

## AI usage

Most code, the first draft of the eval questions and a first draft of this write-up were generated
with Claude, adapting my RAGNova code. All 60 questions were checked against their passages. I ran everything,
made the 30 faithfulness labels and the final failure categories myself, and edited this write-up.
