Retrieval on 52 answerable questions (4 need two documents), 1918 passages from 22 documents. 95% bootstrap CIs in brackets. Latency is retrieval only, median per query.

| Set-up | Hit@1 | Hit@3 | Hit@5 [95% CI] | Hit@10 | MRR@10 [95% CI] | Both@5 (2-doc qs) | p50 latency |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.577 | 0.769 | 0.788 [0.67-0.90] | 0.846 | 0.680 [0.57-0.79] | 0.50 | 2.0 ms |
| FAISS only | 0.365 | 0.615 | 0.712 [0.58-0.83] | 0.808 | 0.520 [0.41-0.63] | 0.00 | 8.3 ms |
| Hybrid (RRF) | 0.519 | 0.750 | 0.788 [0.67-0.88] | 0.904 | 0.653 [0.54-0.75] | 0.25 | 10.1 ms |
| Hybrid + cross-encoder rerank | 0.827 | 0.923 | 0.942 [0.87-1.00] | 0.942 | 0.879 [0.79-0.95] | 0.25 | 76.6 ms |

Hit@5 by question style:

| Set-up | lexical | paraphrase |
|---|---|---|
| BM25 only | 0.909 | 0.700 |
| FAISS only | 0.909 | 0.567 |
| Hybrid (RRF) | 0.955 | 0.667 |
| Hybrid + cross-encoder rerank | 1.000 | 0.900 |
